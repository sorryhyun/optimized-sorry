"""What an INT8 MOSS-Image's block linears run beside their kernels: a calibrated mean taken off the
input, and the LoRAs, which stay out of the weights. As anima_lora's MOSS generation
(``library/moss/dit_int8/base.py``).

Mean: the kernel scales each token by its largest value, and part of that is one vector every token
shares. ``W x = W (x - mean) + W mean`` holds for any mean, so the kernel rounds the smaller
``x - mean`` and ``W mean`` goes in as its bias. ``channel_mean.safetensors`` is anima_lora's
``library/moss/calibration/channel_mean.safetensors``: one vector for each of the 252 block linears,
measured on Base without a LoRA. ``W mean`` is computed here from the weights as loaded, with what is
merged into them, once per load.

LoRA: ComfyUI merges one into an INT8 weight by rounding the sum to INT8 again, stochastically, which
loses a GPTQ file's weights. Here ``up(down(x))`` is added to the kernel's output instead.
"""

import contextlib
import hashlib
import logging
import uuid
from functools import lru_cache
from pathlib import Path

import comfy.ops
import comfy.patcher_extension
import comfy.utils
import torch
from comfy.quant_ops import QuantizedTensor
from comfy.weight_adapter import LoRAAdapter

logger = logging.getLogger(__name__)

MEANS = Path(__file__).with_name("channel_mean.safetensors")
WRAPPER_KEY = "optimized_sorry_int8_sides"
KEY = "_optimized_sorry_sides_of"
REFS = "diffusion_model.preprocess_refs"
# sha256 of Base's bf16 ``final_norm_video.weight``, which a LoRA leaves alone.
BASE_NORM = "441ae61b1be782d5059fa2c262424680616db9c7c1ec7ec12de9ae08ed43ecc6"


def is_base(dit):
    weight = dit.final_norm_video.weight.detach().to("cpu", torch.bfloat16).contiguous()
    return hashlib.sha256(weight.view(torch.uint8).numpy().tobytes()).hexdigest() == BASE_NORM


@lru_cache(maxsize=8)
def _with_sides(cls):
    """``cls`` (a ComfyUI quantized Linear) with its mean and its LoRA. One class for all of a
    model's linears, their tensors as attributes, so that its compiled blocks share a graph."""

    def _forward(self, input, weight, bias):
        x = input
        if self.input_mean is not None:
            if input.dtype == self.input_mean.dtype:
                x = input - self.input_mean
            else:  # an isolated ref's bf16 stream
                x = (input.float() - self.input_mean).to(input.dtype)
            bias = self.input_mean_out.to(input.dtype)
        out = torch.nn.functional.linear(x, weight, bias)
        if self.lora_down is not None:
            low = torch.nn.functional.linear(input, self.lora_down.to(input.dtype))
            out = out + torch.nn.functional.linear(low, self.lora_up.to(input.dtype))
        return out

    return type(f"Sided{cls.__name__}", (cls,), {"_forward": _forward})


def _mean_out(module, mean):
    """``W mean`` in fp32, ``W`` as the module's forward would get it."""
    with comfy.ops.CastBiasWeightContext(
        module,
        dtype=module.weight.dtype,
        device=mean.device,
        bias_dtype=torch.float32,
        offloadable=True,
        compute_dtype=torch.float32,
        want_requant=True,
    ) as (weight, _):
        weight = weight.to(dtype=torch.float32)
        if isinstance(weight, QuantizedTensor):
            weight = weight.dequantize()
        return weight @ mean


def _fused_lora(linear_input_act, modules):
    """``comfy.ops.linear_input_act`` with the LoRAs of ``modules``, whose ``lora_down`` is INT8."""

    def with_lora(linear, x, input_act, act_weight=None, act_eps=0.0, residual=None, residual_scale=None):
        out = linear_input_act(linear, x, input_act, act_weight, act_eps, residual, residual_scale)
        if linear not in modules:
            return out
        low = linear.lora_down.linear_input_act(
            x, None, input_act=input_act, input_act_weight=act_weight, input_act_eps=act_eps
        )
        return out + torch.nn.functional.linear(low.to(out.dtype), linear.lora_up.to(out.dtype))

    return with_lora


def _is_side(patch):
    """Whether a ComfyUI weight patch is a plain LoRA on the whole weight or on a slice of its rows
    (one of a fused ``qkv``). LoKr, DoRA and the rest need the weight and stay merged."""
    _, adapter, strength_model, offset, function = patch
    return (
        isinstance(adapter, LoRAAdapter)
        and all(w is None for w in adapter.weights[3:6])  # mid, dora_scale, reshape
        and strength_model == 1.0
        and function is None
        and (offset is None or offset[0] == 0)
    )


def _take_loras(model, linears):
    """Takes the LoRAs on ``linears`` out of ``model``'s weight patches: ``{name: (down, up)}``, all
    of a linear's LoRAs in one pair, with strength and alpha in ``up``. A linear with a patch that
    has to be merged keeps all of its patches."""
    loras = {}
    for name, module in linears.items():
        key = f"diffusion_model.{name}.weight"
        patches = model.patches.get(key)
        if not patches or not all(_is_side(p) for p in patches):
            continue
        downs, ups = [], []
        for strength, adapter, _, offset, _ in patches:
            up, down, alpha = (w.float() if isinstance(w, torch.Tensor) else w for w in adapter.weights[:3])
            scale = strength * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
            rows = torch.zeros(module.weight.shape[0], up.shape[1], device=up.device)
            start, size = (0, rows.shape[0]) if offset is None else offset[1:]
            rows[start : start + size] = up * scale
            downs.append(down)
            ups.append(rows)
        loras[name] = torch.cat(downs), torch.cat(ups, dim=1)
        del model.patches[key]
    if loras:
        model.patches_uuid = uuid.uuid4()
    return loras


def int8_sides_(model, compiled=True, means=True):
    """Puts the mean and the LoRAs on an INT8 MOSS-Image patcher, in place: the mean on Base with
    ``means``. After the compile patch, whose clone can run another DiT, and after whatever patches
    the reference pass.

    Uncompiled, ``ffn_down``'s activation is part of the INT8 kernel and costs a fifth of the forward
    outside it, so nothing gets at the linear's input: it goes without the mean, and its LoRA's
    ``down`` runs as a small INT8 kernel with the same activation (:func:`_fused_lora`)."""
    kind = comfy.patcher_extension.WrappersMP.APPLY_MODEL
    model.remove_wrappers_with_key(kind, WRAPPER_KEY)
    base, dit = model.model, model.get_model_object("diffusion_model")
    linears = {
        f"layers.{i}.proj.{name}": module
        for i, block in enumerate(dit.layers)
        for name, module in block.proj.items()
    }
    fused = set() if compiled else {name for name in linears if name.endswith("ffn_down")}
    if any(
        getattr(m, "quant_format", None) != "int8_tensorwise" or m.bias is not None or m._full_precision_mm
        for m in linears.values()
    ):
        return
    centres = {}
    if means and is_base(dit):
        file = comfy.utils.load_torch_file(str(MEANS))
        centres = {name: file[name.replace(".qkv", ".q")] for name in linears if name not in fused}  # q, k and v read one input
    loras = _take_loras(model, linears)
    linears = {name: m for name, m in linears.items() if name in centres or name in loras}
    if not linears:
        return
    logger.info(
        "Optimized Sorry: MOSS-Image INT8: input means on %d linears, LoRA beside the weights on %d.",
        len(centres),
        len(loras),
    )
    token = object()

    def set_up(device):
        # what is merged into the weights now: the patcher's LoRAs, and a scheduled one's hooks
        hooks = getattr(getattr(base, "current_patcher", None), "current_hooks", None)
        now = (token, getattr(base, "current_weight_patches_uuid", None), hooks, device)
        if getattr(dit, KEY, None) == now:
            return
        for name, module in linears.items():
            down, up = loras.get(name, (None, None))
            module.lora_down = None if down is None else down.to(device)
            module.lora_up = None if up is None else up.to(device)
            if name in fused:
                module.lora_down = module.weight.requantize_from_float(
                    module.lora_down, scale="recalculate", stochastic_rounding=0
                )
            module.input_mean = module.input_mean_out = None
            if name in centres:
                # fp16 as the blocks' inputs, so that taking it off is one op; W mean is of the same
                module.input_mean = centres[name].to(device, torch.float16)
                module.input_mean_out = _mean_out(module, module.input_mean.float())
        setattr(dit, KEY, now)

    @contextlib.contextmanager
    def sides(device):
        set_up(device)
        saved = [
            (m, type(m), m.__dict__.get("comfy_force_forward")) for name, m in linears.items() if name not in fused
        ]
        act = comfy.ops.linear_input_act
        if not fused.isdisjoint(loras):
            comfy.ops.linear_input_act = _fused_lora(act, {linears[name] for name in fused if name in loras})
        for module, cls, _ in saved:
            module.__class__ = _with_sides(cls)
            if module.lora_down is not None:
                module.comfy_force_forward = True  # ffn_down through its forward, not the fused kernel
        try:
            yield
        finally:
            comfy.ops.linear_input_act = act
            for module, cls, force in saved:
                module.__class__ = cls
                if force is not None:
                    module.comfy_force_forward = force
                else:
                    module.__dict__.pop("comfy_force_forward", None)

    def wrapper(executor, x, *args, **kwargs):
        with sides(x.device):
            return executor(x, *args, **kwargs)

    model.add_wrapper_with_key(kind, WRAPPER_KEY, wrapper)

    # ComfyUI runs isolated references once, ahead of the sampler and outside the wrapper
    preprocess = model.object_patches.get(REFS) or type(dit).preprocess_refs.__get__(dit)
    preprocess = getattr(preprocess, "without_sides", preprocess)  # an earlier node's

    def preprocess_refs(refs, transformer_options={}):
        with sides(refs[0].device):
            return preprocess(refs, transformer_options)

    preprocess_refs.without_sides = preprocess
    model.add_object_patch(REFS, preprocess_refs)
