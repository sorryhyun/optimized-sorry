"""Anima's attention on the sm_120 FlashAttention build's fp16-input path, as anima_lora's
``networks/attention_dispatch.py`` runs it: every DiT attention call with head dim 128 and no
mask goes to ``flash_attn_f16in_func``, cross-attention included. ComfyUI's own flash path calls
``flash_attn_func``, whose fp16 forward skips calls under 1024 keys (Anima's 512-key
cross-attention) and takes QKᵀ's accumulation from ``FLASH_ATTN_FP16ACC_FWD`` for every call.

``s_acc`` per call follows ``S_ACC_FP32_SELF_BLOCKS`` in anima_lora: QKᵀ in two fp16
accumulators on every call of the 28-block base but the self-attention of blocks 6 and 25. Block
25's raw logits reach 2,400; block 6 is in the table for a LoRA's gradients in training and is
kept here so the node samples as anima_lora does. A depth outside the table, a wheel without
``s_acc`` or ``FLASH_ATTN_FP16ACC_FWD`` set leave the wheel's default (fp32 QKᵀ, fp16 PV).
Self-attention is told from cross-attention by its key count: a cross call with as many keys as
queries takes the self table, which only moves those two blocks' cross calls to fp32.

The running block's mode reaches the calls through hooks on the blocks and a module global
(``_S_ACC``), not ``transformer_options['block_index']``: per-block compile drops the options'
guards, so the index stays the first traced block's, while the global is guarded by its value
and the blocks share one graph per mode.

The patch is an ``optimized_attention_override`` in the MODEL's transformer options, so it
works whatever attention ComfyUI was launched with; calls it does not take go to the override
it found or to that attention.

O is written in fp16 (``out_dtype``, wheel 261222 on) for a model that computes in fp16; an older
wheel writes bf16, which is cast.

A copy of ComfyUI-Anima_lora-Adapter's ``fa2.py`` (3.18.1), with that ``out_dtype``.
"""

import inspect
import logging
import os

import comfy.patcher_extension
import torch

logger = logging.getLogger(__name__)

try:
    from flash_attn import flash_attn_f16in_func, flash_attn_f16in_takes
except ImportError:
    flash_attn_f16in_func = flash_attn_f16in_takes = None

OUT_DTYPE = flash_attn_f16in_func is not None and "out_dtype" in inspect.signature(flash_attn_f16in_func).parameters

OVERRIDE_KEY = "optimized_attention_override"
# Self-attention blocks that keep QKᵀ on fp32 accumulation, by DiT depth (anima_lora's
# networks/attention_dispatch.py). A depth that is not a key has not been measured.
S_ACC_FP32_SELF_BLOCKS = {28: (6, 25)}


def per_call_s_acc():
    """Whether calls can pick their own QKᵀ accumulation: a wheel with ``s_acc`` and no
    ``FLASH_ATTN_FP16ACC_FWD`` in the environment (it then decides for every call)."""
    return (
        flash_attn_f16in_func is not None
        and "FLASH_ATTN_FP16ACC_FWD" not in os.environ
        and "s_acc" in inspect.signature(flash_attn_f16in_func).parameters
    )


# The running block's self-attention ``s_acc``: None outside a block, -1 for the wheel's default.
_S_ACC = None
BLOCK_ATTR = "sorry_fa2_s_acc"
MARK_KEY = "optimized_sorry_fa2_s_acc"


def _enter_block(block, args):
    global _S_ACC
    _S_ACC = getattr(block, BLOCK_ATTR)


def _leave_block(block, args, output):
    global _S_ACC
    _S_ACC = None


def mark_blocks(dit, table):
    """Writes each block's ``s_acc`` on it (-1 where ``table`` is None) and, once per block, the
    hooks that make it the running one during the block's forward. They stay on the DiT, which
    the MODEL's clones share; without this override nothing reads what the hooks set."""
    if getattr(dit, BLOCK_ATTR, False) == (table,):
        return
    for i, block in enumerate(dit.blocks):
        hooked = hasattr(block, BLOCK_ATTR)
        setattr(block, BLOCK_ATTR, -1 if table is None else table[i])
        if not hooked:
            block.register_forward_pre_hook(_enter_block)
            block.register_forward_hook(_leave_block, always_call=True)
    setattr(dit, BLOCK_ATTR, (table,))


def mark_wrapper(table):
    """``DIFFUSION_MODEL`` wrapper that marks the DiT it runs on: a compiled MODEL can run a
    non-dynamic delegate, which is another DiT than the one this patch saw."""

    def wrapper(executor, *args, **kwargs):
        mark_blocks(executor.class_obj, table)
        return executor(*args, **kwargs)

    return wrapper


def self_s_acc_table(num_blocks):
    """Per block, the self-attention's ``s_acc``; ``None`` for the wheel's default."""
    if not per_call_s_acc() or num_blocks not in S_ACC_FP32_SELF_BLOCKS:
        return None
    return [0 if i in S_ACC_FP32_SELF_BLOCKS[num_blocks] else 1 for i in range(num_blocks)]


def fa2_fp16_(model):
    """Installs the override on ``model``, a patcher already cloned for this node. Returns
    whether it did."""
    if flash_attn_f16in_func is None:
        logger.info("Anima FA2 fp16: no flash_attn_f16in_func (the sm_120 build), attention left as launched.")
        return False
    dit = model.get_model_object("diffusion_model")
    if not all(hasattr(dit, name) for name in ("blocks", "final_layer", "t_embedding_norm")):
        logger.warning("Anima FA2 fp16: not an Anima DiT, leaving this model as it is.")
        return False
    table = self_s_acc_table(len(dit.blocks))
    model.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MARK_KEY)
    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MARK_KEY, mark_wrapper(table))
    options = dict(model.model_options.get("transformer_options", {}))
    previous = options.get(OVERRIDE_KEY)

    def override(func, *args, **kwargs):
        # torch_attention_op: q, k, v as (B, H, S, D), heads, skip_reshape=True, out (B, S, H*D)
        if len(args) == 4 and kwargs.get("skip_reshape") and not kwargs.get("skip_output_reshape") and kwargs.get("mask") is None:
            s_acc = _S_ACC
            q, k, v = (t.transpose(1, 2) for t in args[:3])
            if s_acc is not None and flash_attn_f16in_takes(q, k, v):
                extra = {}
                if s_acc >= 0:
                    extra["s_acc"] = s_acc if q.shape[1] == k.shape[1] else 1
                if OUT_DTYPE and args[2].dtype == torch.float16:
                    extra["out_dtype"] = torch.float16
                out = flash_attn_f16in_func(q, k, v, softmax_scale=kwargs.get("scale"), **extra)
                return out.flatten(2).to(args[2].dtype)
        if previous is not None:
            return previous(func, *args, **kwargs)
        return func(*args, **kwargs)

    options[OVERRIDE_KEY] = override
    model.model_options["transformer_options"] = options
    if table is None:
        logger.info("Anima FA2 fp16: QKᵀ on the wheel's default accumulation (%d blocks).", len(dit.blocks))
    return True

