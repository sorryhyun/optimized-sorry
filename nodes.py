"""Optimized Sorry: per-block compile, the fp32 residual stream and the sm_120 FA2 fp16 path
in one place, for Anima and MOSS-Image, as a MODEL patch or as a diffusion-model loader.

The model is told by its DiT: ``blocks`` / ``final_layer`` / ``t_embedding_norm`` is Anima,
``layers`` / ``video_embedder`` / ``text_embedder`` is MOSS-Image. Another model gets the
per-block compile only. Anima and MOSS-Image always get the fp32 stream; a model already
in fp32 has nothing to widen and is left as it is.

An unquantized Anima computes its block GEMMs in fp16 instead of bf16 when its attention is the
FlashAttention build with an fp16 output (``anima_fa2.OUT_DTYPE``), as anima_lora does: the
GEMMs accumulate in fp32 either way, so the time is level and the error is about a third. The
loader holds the weights in fp16, so a LoRA node after it rounds to fp16 too; the patch node can
only change the compute dtype, and what ComfyUI merges into bf16 weights stays rounded to bf16.

MOSS-Image's blocks take and give fp16 under the same condition, on an unquantized file and on an
INT8 one, whose kernels then read and write fp16 (:func:`compute_fp16_moss_`). On an INT8 Base the kernels also round their inputs less a calibrated mean, and
INT8 blocks run a LoRA beside the weights instead of merged into them (:mod:`.moss.int8`).

A VAE connected to either node comes back in fp16 if it is the Qwen-Image VAE Anima uses, which
ComfyUI runs in bf16, or the FLUX.2 VAE MOSS-Image uses, which the moss-image node's loaders hold
in fp32 (:func:`vae_fp16`).

The patches go on in one order: stream, then FA2 (both are wrappers, object patches and
transformer options, which ``clone`` copies), then compile, whose non-dynamic clone keeps
them. The stream keys are the Adapter's and the Toolkit's, so on a MODEL that already went
through those nodes the stream is replaced, not stacked; a second FA2 override takes the
calls first and hands the rest to the earlier one.
"""

from __future__ import annotations

import logging
import uuid

import comfy.model_detection
import comfy.model_management
import comfy.sd
import comfy.utils
import folder_paths
import torch
from comfy.ldm.wan.vae import WanVAE

from .anima import fa2 as anima_fa2, stream as anima_stream
from .kernels import fa2_loaded
from .block_compile import compile_blocks, compile_moss_layers, cpp_compiler_available
from .moss import fa2 as moss_fa2, int8 as moss_int8, stream as moss_stream

logger = logging.getLogger(__name__)

# default: the attention ComfyUI was launched with. optimized: the sm_120 FlashAttention build
# (github.com/sorryhyun/flash-attention-fp16), falling back to default where it is missing.
ATTENTIONS = ("default", "optimized")


def model_kind(dit):
    if all(hasattr(dit, name) for name in ("blocks", "final_layer", "t_embedding_norm")):
        return "anima"
    if all(hasattr(dit, name) for name in ("layers", "video_embedder", "text_embedder")):
        return "moss"
    return None


def _takes_fp16(attention):
    return attention == "optimized" and anima_fa2.OUT_DTYPE


def file_takes_fp16(state):
    """Whether a state dict is an unquantized Anima that ComfyUI would load in bf16 of its own
    choice, not by a launch flag (``--bf16-unet``)."""
    prefix = comfy.model_detection.unet_prefix_from_state_dict(state)
    if f"{prefix}llm_adapter.blocks.0.cross_attn.q_proj.weight" not in state:
        prefix = ""
        if "llm_adapter.blocks.0.cross_attn.q_proj.weight" not in state:
            return False
    weights = comfy.utils.weight_dtype(state, prefix)
    return (
        weights in (torch.bfloat16, torch.float32)
        and not any(k.endswith(".comfy_quant") for k in state)
        and not comfy.model_management.args.bf16_unet
        and comfy.model_management.unet_dtype(
            supported_dtypes=[torch.bfloat16, torch.float16, torch.float32], weight_dtype=weights
        )
        == torch.bfloat16
    )


def compute_fp16_(model):
    """Sets fp16 as the compute dtype of an unquantized bf16 Anima patcher. Returns whether it did."""
    if (
        model.model.get_dtype() != torch.bfloat16
        or anima_stream.compute_dtype(model) != torch.bfloat16
        or model.model.model_config.quant_config is not None
        or comfy.model_management.args.bf16_unet
    ):
        return False
    model.set_model_compute_dtype(torch.float16)
    if model.patches:
        logger.info(
            "Optimized Sorry: this Anima holds bf16 weights, so its LoRA is rounded to bf16. "
            "Load Diffusion Model (Optimized Sorry) before the LoRA nodes keeps it in fp16."
        )
    return True


def compute_fp16_moss_(model):
    """Sets fp16 as the compute dtype of a bf16 MOSS-Image patcher, quantized or not: the block
    linears' inputs and outputs, beside the fp32 stream. Returns whether it computes in fp16 now,
    which it may have done before (this node after its loader)."""
    if anima_stream.compute_dtype(model) == torch.float16:
        return True
    if anima_stream.compute_dtype(model) != torch.bfloat16 or comfy.model_management.args.bf16_unet:
        return False
    if model.model.model_config.quant_config is None:
        model.set_model_compute_dtype(torch.float16)
    else:
        # set_model_compute_dtype also forces a weight cast, and on a plain patcher (the compiled
        # one) that dequantizes every INT8 weight and runs a float matmul, twice the time
        model.add_object_patch("manual_cast_dtype", torch.float16)
        model.patches_uuid = uuid.uuid4()
    return True


def vae_fp16(vae):
    """``vae`` in fp16, sharing nothing with the one given, if it is the Qwen-Image VAE (Wan 2.1's
    class) in ComfyUI's default bf16 or the FLUX.2 VAE (the one with a BatchNorm on its latent)
    in the fp32 the moss-image node's loaders fix; else ``vae`` as it is, ``--bf16-vae`` and
    ``--fp32-vae`` included. Activations peak near 23 and 590."""
    if vae is None:
        return vae
    args = comfy.model_management.args
    if isinstance(vae.first_stage_model, WanVAE):
        takes = vae.vae_dtype == torch.bfloat16 and not args.bf16_vae
    elif getattr(vae.first_stage_model, "bn", None) is not None:
        takes = (
            vae.vae_dtype == torch.float32
            and not args.fp32_vae
            and comfy.model_management.should_use_fp16(vae.device)
        )
    else:
        takes = False
    if not takes:
        return vae
    logger.info("Optimized Sorry: the VAE runs in fp16.")
    return comfy.sd.VAE(sd=vae.get_sd(), device=vae.device, dtype=torch.float16)


def optimize(model, attention="optimized"):
    """A clone of ``model`` with the fp32 stream and the chosen patches; ``model`` itself is
    not changed."""
    dit = model.get_model_object("diffusion_model")
    kind = model_kind(dit)
    stream = False
    fa2 = False
    compile = cpp_compiler_available()

    if kind == "anima":
        m = model.clone()
        if _takes_fp16(attention):
            compute_fp16_(m)
        # The stream gives the INT8 kernels their fp32 input; a model already in fp32 has no
        # stream to widen and gets that alone.
        stream = anima_stream.stream_fp32_(m)
        if not stream:
            anima_stream.int8_kernel_fp32_(m)
        if attention == "optimized":
            fa2 = anima_fa2.fa2_fp16_(m)
        logger.info("Optimized Sorry: Anima computes in %s.", anima_stream.compute_dtype(m))
        if torch.backends.cuda.matmul.allow_fp16_accumulation and anima_stream.compute_dtype(m) == torch.float16:
            logger.info(
                "Optimized Sorry: --fast fp16_accumulation is on; the fp16 blocks run faster and "
                "lose most of their precision gain over bf16."
            )
        if compile:
            m = compile_blocks(m)
    elif kind == "moss":
        stream = moss_stream.is_core_moss(dit) and model.model.get_dtype_inference() != torch.float32
        if stream:
            m = moss_stream.stream_fp32_core(model)
        else:
            if not moss_stream.is_core_moss(dit):
                logger.warning(
                    "Optimized Sorry: the fp32 stream runs on ComfyUI's own MOSS-Image model, not "
                    "the moss-image node's DiT, which keeps its own stream. Load the file with "
                    "this node's loader, MOSS-Image Loader or Load Diffusion Model for it."
                )
            m = model.clone()
        half = stream and attention == "optimized" and moss_fa2.OUT_DTYPE and compute_fp16_moss_(m)
        if attention == "optimized":
            fa2 = moss_fa2.fa2_fp16_(m)
        if compile:
            m = compile_moss_layers(m)
        if half:
            moss_stream.ref_stream_bf16_(m)
            if not compile:
                moss_stream.fused_act_fp16_(m)
        if stream and m.model.model_config.quant_config is not None:
            moss_int8.int8_sides_(m, compiled=compile, means=half)
        logger.info("Optimized Sorry: MOSS-Image computes in %s.", anima_stream.compute_dtype(m))
    else:
        logger.info(
            "Optimized Sorry: %s is neither Anima nor MOSS-Image; the stream and the optimized "
            "attention leave it as it is.",
            type(dit).__name__,
        )
        m = compile_blocks(model) if compile else model
    logger.info(
        "Optimized Sorry: %s, fp32 stream %s, optimized attention %s, compile %s.",
        kind or type(dit).__name__,
        stream,
        fa2,
        compile,
    )
    return m


def _options():
    return {
        # optimized by default where the build is installed; INPUT_TYPES is read anew on
        # every page load, so a restart after installing it is enough.
        "attention": (ATTENTIONS, {
            "default": "optimized" if fa2_loaded() else "default",
            "tooltip": "optimized: the blocks' attention on the RTX 50-series FlashAttention "
            "build (sm_120, github.com/sorryhyun/flash-attention-fp16) with fp16 accumulation "
            "and anima_lora's per-block QKᵀ table. Picking it without the build opens its "
            "install guide; the node then runs ComfyUI's attention. default: ComfyUI's attention.",
        }),
    }


# On both nodes, after the required inputs, so saved workflows keep their widgets.
_VAE_INPUT = {
    "vae": ("VAE", {
        "tooltip": "Optional. The Qwen-Image VAE (Anima's) comes out in fp16 instead of ComfyUI's "
        "bf16: closer to an fp32 decode at the same speed. The FLUX.2 VAE (MOSS-Image's) comes out "
        "in fp16 where its loader holds it in fp32: faster, on less VRAM. Use the VAE output for "
        "VAE Decode. Another VAE passes through unchanged.",
    }),
}


class DiTModelSorry:
    """The patches on a MODEL from any loader (LoRA and adapter loaders before it)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), **_options()}, "optional": _VAE_INPUT}

    RETURN_TYPES = ("MODEL", "VAE")
    FUNCTION = "patch"
    CATEGORY = "advanced/model"
    DESCRIPTION = (
        "Per-block torch.compile, the fp32 residual stream and the sm_120 FlashAttention "
        "fp16 path for Anima and MOSS-Image, applied in the right order. Place it after the "
        "loader and LoRA nodes, before the sampler. With a LoRA on Anima, load the file with "
        "Load Diffusion Model (Optimized Sorry): its weights are fp16 and round the LoRA less."
    )

    def patch(self, model, attention="optimized", vae=None):
        return (optimize(model, attention), vae_fp16(vae))


def fuse_int8_qkv(state):
    """A MOSS-Image INT8 file's ``proj.q`` / ``k`` / ``v`` rows as one ``proj.qkv``, the
    fused layout ComfyUI detects (ComfyUI-MOSS-Toolkit's ``loader.py``). No other model
    has these keys."""
    heads = [k[: -len("q.comfy_quant")] for k in state if k.endswith(".proj.q.comfy_quant")]
    for head in heads:
        for suffix in ("weight", "weight_scale"):
            rows = [state.pop(f"{head}{p}.{suffix}") for p in "qkv"]
            state[f"{head}qkv.{suffix}"] = torch.cat(rows)
        state[f"{head}qkv.comfy_quant"] = state.pop(f"{head}q.comfy_quant")
        del state[f"{head}k.comfy_quant"], state[f"{head}v.comfy_quant"]
    return state


def cast_file_weights_(model):
    """With dynamic VRAM on, ComfyUI's Linear and Embedding keep the file's dtype and the dynamic
    patcher casts them to the model's as it loads. A plain patcher (compile's) casts nothing, so
    a file in another dtype than the model's is cast here. Models that cast on every call
    (a manual cast, a quantized file) are left alone."""
    base = model.model
    if model.is_dynamic() or base.manual_cast_dtype is not None or base.model_config.quant_config is not None:
        return
    for module in base.diffusion_model.modules():
        for name, param in module.named_parameters(recurse=False):
            dtype = getattr(module, f"{name}_comfy_model_dtype", None)
            if dtype is not None and param.dtype != dtype:
                param.data = param.data.to(dtype)


def load_file_dit(path, options, disable_dynamic=False, prefer_fp16=False):
    """A diffusion-model file, as ``Load Diffusion Model`` after :func:`fuse_int8_qkv`. It is
    the patcher's ``cached_patcher_init``, which compile's non-dynamic clone reloads through.
    ``prefer_fp16`` holds an unquantized Anima in fp16 (:func:`file_takes_fp16`)."""
    state, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    if prefer_fp16 and "dtype" not in options and file_takes_fp16(state):
        options = {**options, "dtype": torch.float16}
    model = comfy.sd.load_diffusion_model_state_dict(
        fuse_int8_qkv(state), model_options=options, metadata=metadata, disable_dynamic=disable_dynamic
    )
    if model is None:
        raise RuntimeError(f"Optimized Sorry Loader: could not detect the model type of {path}")
    cast_file_weights_(model)
    model.cached_patcher_init = (load_file_dit, (path, options))
    return model


class DiTModelSorryLoader:
    """``Load Diffusion Model`` with the patches on what it loads."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("diffusion_models"),),
                **_options(),
            },
            "optional": _VAE_INPUT,
        }

    RETURN_TYPES = ("MODEL", "VAE")
    FUNCTION = "load"
    CATEGORY = "loaders"
    DESCRIPTION = (
        "Loads a DiT from models/diffusion_models/ (Anima or MOSS-Image: fp16, bf16, fp8 or INT8) "
        "with per-block torch.compile, the fp32 residual stream and the sm_120 "
        "FlashAttention fp16 path. A merged CJK checkpoint goes through Anima Merged Loader "
        "and the Optimized Sorry node instead."
    )

    def load(self, unet_name, attention="optimized", vae=None):
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model = load_file_dit(path, {}, prefer_fp16=_takes_fp16(attention))
        return (optimize(model, attention), vae_fp16(vae))


NODE_CLASS_MAPPINGS = {
    "DiTModelSorry": DiTModelSorry,
    "DiTModelSorryLoader": DiTModelSorryLoader,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DiTModelSorry": "Optimized Sorry",
    "DiTModelSorryLoader": "Load Diffusion Model (Optimized Sorry)",
}
