"""fp32 residual stream for Anima, as anima_lora's ``--stream fp32``
(``library/anima/stream.py``): the stream, modulation, embedder and head run in fp32 around
the block GEMMs, which stay in the model's compute format (fp16 or bf16, or INT8 / fp8 on a
quantized file). The q / k norms and RoPE run in fp32 too: ComfyUI fuses them into one kernel that
follows its input's dtype, so forward hooks widen what ``q_proj`` and ``k_proj`` return, and
an ``attn_op`` object patch rounds q and k back on entry to FA2.

No weight changes, so any loaded MODEL can be patched. An ``APPLY_MODEL`` wrapper keeps the
fp32 input that ``_apply_model`` would truncate, and a ``DIFFUSION_MODEL`` wrapper hands it
to the forward with an fp32 context, which ``final_layer`` reads for its dtype. Both read
the live modules, so a Block Compile rebuild downstream is fine. Pre-hooks on the linears
that read the stream cast their input back to the compute dtype, or the fp32 embedding
would pull every GEMM to fp32 (``Block.forward`` takes ``compute_dtype`` from it); they are
object patches, so they exist before a compiled block is first traced.

``comfy_kitchen.int8_linear`` rounds the value, scale and quotient to bf16 around its
activation division on a bf16 input (comfy-kitchen#289). :func:`int8_kernel_fp32_` gives
each INT8 block linear an fp32 input and rounds its output back, as anima_lora's
``Int8TrainLinear`` does. A kitchen that divides in fp32 (:mod:`..kitchen`, the
comfy-kitchen fork) needs none of it: a linear that reads the fp32 stream keeps its fp32
input and only has its output rounded back, and every other one is left alone.

A copy of ComfyUI-Anima_lora-Adapter's ``stream.py`` (3.17.0) without its nodes, with that
kitchen check in :func:`int8_kernel_fp32_`, and with :func:`compute_dtype` and
:func:`adapter_fp32_`. The wrapper and hook keys are the
Adapter's, so a MODEL patched by both carries one stream, not two.
"""

import logging
from collections import OrderedDict

import comfy.model_management
import comfy.patcher_extension
import torch
from comfy.ldm.modules.attention import AttentionTensorContainer

from ..kitchen import kernel_divides_fp32

logger = logging.getLogger(__name__)

WRAPPER_KEY = "anima_lora_stream_fp32"
XC_KEY = "anima_lora_stream_xc"
# ``output_proj`` and ``layer2`` read GEMM outputs.
STREAM_READERS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "cross_attn.q_proj",
    "cross_attn.k_proj",
    "cross_attn.v_proj",
    "mlp.layer1",
)
QK_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "cross_attn.q_proj",
    "cross_attn.k_proj",
)
STREAM_MODES = ("fp32", "bf16")


def compute_dtype(model):
    """The dtype ``model``'s GEMMs run in. ``get_dtype_inference`` reads the shared module, which
    holds a ``set_model_compute_dtype`` of this patcher only while it is loaded."""
    manual = model.get_model_object("manual_cast_dtype")
    return model.model.get_dtype() if manual is None else manual


def _fp32_ops(dit):
    """The weighted ops that read fp32: everything but the block GEMMs."""
    yield dit.x_embedder
    yield dit.t_embedder
    yield dit.t_embedding_norm
    yield dit.final_layer
    for block in dit.blocks:
        yield block.adaln_modulation_self_attn
        yield block.adaln_modulation_cross_attn
        yield block.adaln_modulation_mlp
        for attn in (block.self_attn, block.cross_attn):
            yield attn.q_norm
            yield attn.k_norm


def apply_model_wrapper(executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
    base = executor.class_obj
    xc = base.model_sampling.calculate_input(t, x)
    if c_concat is not None:
        xc = torch.cat((xc, comfy.model_management.cast_to_device(c_concat, xc.device, xc.dtype)), dim=1)
    transformer_options = {**transformer_options, XC_KEY: xc.float()}
    return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)


def diffusion_model_wrapper(executor, x, timesteps, context, fps=None, padding_mask=None, **kwargs):
    """Casts the ops below for the one call, which dynamic VRAM does anyway and a fully
    loaded plain patcher does not, so clones without the patch stay untouched."""
    xc = kwargs["transformer_options"].get(XC_KEY)
    if xc is None:  # called around apply_model
        return executor(x, timesteps, context, fps, padding_mask, **kwargs)
    uncast = [
        m
        for op in _fp32_ops(executor.class_obj)
        for m in op.modules()
        if getattr(m, "comfy_cast_weights", True) is False
    ]
    for module in uncast:
        module.comfy_cast_weights = True
    try:
        return executor(xc, timesteps, context.float(), fps, padding_mask, **kwargs)
    finally:
        for module in uncast:
            module.comfy_cast_weights = False


def _add_hook(model, key, hook):
    hooks = OrderedDict(model.get_model_object(key))
    hooks[WRAPPER_KEY] = hook
    model.add_object_patch(key, hooks)


def int8_kernel_fp32_(model, stream=False):
    """Patches ``model``'s INT8 block linears; returns their module paths. A linear that
    dequantizes (no int8 compute on this device) is left as it is. On a kitchen that divides
    in fp32, only the linears that read the fp32 ``stream`` get a hook, which rounds their
    output (in their input's dtype) back to the compute dtype."""
    dit = model.get_model_object("diffusion_model")
    compute = compute_dtype(model)
    native = None

    def to_fp32(_module, inputs):
        return (inputs[0].float(), *inputs[1:])

    def to_compute(_module, _inputs, output):
        return output.to(compute)

    paths = set()
    for i, block in enumerate(dit.blocks):
        for name, module in block.named_modules():
            if (
                getattr(module, "quant_format", None) == "int8_tensorwise"
                and not getattr(module, "_full_precision_mm", False)
            ):
                path = f"diffusion_model.blocks.{i}.{name}"
                if native is None:
                    native = kernel_divides_fp32()
                if not native:
                    _add_hook(model, f"{path}._forward_pre_hooks", to_fp32)
                    _add_hook(model, f"{path}._forward_hooks", to_compute)
                elif stream and name in STREAM_READERS:
                    _add_hook(model, f"{path}._forward_hooks", to_compute)
                paths.add(path)
    return paths


def rope_fp32_(model, compute):
    """q and k leave their projections in fp32 and reach FA2 in ``compute``."""

    def to_fp32(_module, _inputs, output):
        return output.to(compute).float()

    def rounded(attn_op):
        def run(q, k, v, **kwargs):
            q = AttentionTensorContainer(q.take().to(compute))
            k = AttentionTensorContainer(k.take().to(compute))
            return attn_op(q, k, v, **kwargs)

        return run

    dit = model.get_model_object("diffusion_model")
    for i, block in enumerate(dit.blocks):
        for name in QK_PROJECTIONS:
            _add_hook(model, f"diffusion_model.blocks.{i}.{name}._forward_hooks", to_fp32)
        for name, attn in (("self_attn", block.self_attn), ("cross_attn", block.cross_attn)):
            model.add_object_patch(f"diffusion_model.blocks.{i}.{name}.attn_op", rounded(attn.attn_op))


def adapter_fp32_(model):
    """The ``llm_adapter`` computes in fp32 on its kept weights, as anima_lora's
    ``adapter_fp32_``. ComfyUI runs it once a conditioning, before the first step, and rounds
    its output to the compute dtype on the way to the blocks, whose cross-attention k / v
    linears read no more than that."""
    if not hasattr(model.get_model_object("diffusion_model"), "llm_adapter"):
        return
    uncast = []

    def widen(adapter, inputs):
        off = [m for m in adapter.modules() if getattr(m, "comfy_cast_weights", True) is False]
        for module in off:
            module.comfy_cast_weights = True
        uncast.extend(off)
        return (inputs[0].float(), *inputs[1:])

    def restore(_adapter, _inputs, _output):
        for module in uncast:
            module.comfy_cast_weights = False
        uncast.clear()

    _add_hook(model, "diffusion_model.llm_adapter._forward_pre_hooks", widen)
    _add_hook(model, "diffusion_model.llm_adapter._forward_hooks", restore)


def stream_fp32_(model, rope=True):
    """Installs the stream on ``model``, a patcher already cloned for this node. Returns
    whether it did: anything it cannot run on stays as it is, so a graph keeps working.
    ``rope=False`` leaves the q / k norms and RoPE in the compute dtype."""
    dit = model.get_model_object("diffusion_model")
    if not all(hasattr(dit, name) for name in ("blocks", "final_layer", "t_embedding_norm")):
        logger.warning("Anima fp32 stream: not an Anima DiT, leaving this model as it is.")
        return False
    compute = compute_dtype(model)
    if compute == torch.float32:
        return False

    def to_compute(_module, inputs):
        return (inputs[0].to(compute), *inputs[1:])

    int8 = int8_kernel_fp32_(model, stream=True)
    for i in range(len(dit.blocks)):
        for name in STREAM_READERS:
            path = f"diffusion_model.blocks.{i}.{name}"
            if path not in int8:
                _add_hook(model, f"{path}._forward_pre_hooks", to_compute)
    if rope:
        rope_fp32_(model, compute)
    adapter_fp32_(model)
    patcher_extension = comfy.patcher_extension
    model.remove_wrappers_with_key(patcher_extension.WrappersMP.APPLY_MODEL, WRAPPER_KEY)
    model.remove_wrappers_with_key(patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
    model.add_wrapper_with_key(patcher_extension.WrappersMP.APPLY_MODEL, WRAPPER_KEY, apply_model_wrapper)
    model.add_wrapper_with_key(patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, diffusion_model_wrapper)
    return True
