"""Whether ``comfy_kitchen``'s INT8 linear divides a bf16 activation in fp32.

Stock comfy-kitchen rounds the value, its scale and the quotient to the input's dtype around
the activation division (comfy-kitchen#289), so :func:`.anima.stream.int8_kernel_fp32_` hands
each INT8 block linear an fp32 input and rounds the output back. The fork
(github.com/sorryhyun/comfy-kitchen, ``0.2.43+anima.*``) divides in fp32 whatever the input,
and a bf16 input then gives what the workaround gives, without the fp32 copy of every
activation.

Probed once on the card, as anima_lora's ``library/int8/linear.py::kernel_divides_fp32``, at a
width for each quantizer kernel a bf16 row can take (1024 columns the old one, 2048 and 3072
the fast ones), with and without ConvRot. The comparison is the one the workaround makes in
ComfyUI, whose INT8 linear returns its input's dtype: a bf16 call against an fp32 call rounded
to bf16. False without a card, or with a kitchen that does not take these arguments.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

_divides_fp32: bool | None = None


def _same(k, convrot, generator):
    import comfy_kitchen

    x = torch.randn(64, k, device="cuda", generator=generator).bfloat16()
    wq = torch.randint(-127, 128, (256, k), device="cuda", generator=generator, dtype=torch.int8)
    s = torch.ones(256, 1, device="cuda")

    def run(a):
        return comfy_kitchen.int8_linear(a, wq, s, out_dtype=a.dtype, convrot=convrot, convrot_groupsize=256)

    return torch.equal(run(x), run(x.float()).bfloat16())


def kernel_divides_fp32() -> bool:
    global _divides_fp32
    if _divides_fp32 is None:
        _divides_fp32 = False
        if torch.cuda.is_available():
            try:
                g = torch.Generator(device="cuda").manual_seed(0)
                _divides_fp32 = all(_same(k, c, g) for c in (True, False) for k in (1024, 2048, 3072))
            except Exception as exc:  # noqa: BLE001 - any failure keeps the workaround
                logger.info("Optimized Sorry: comfy_kitchen probe failed (%s); INT8 inputs stay fp32.", exc)
        logger.info(
            "Optimized Sorry: comfy_kitchen %s its INT8 activations in fp32%s.",
            "divides" if _divides_fp32 else "does not divide",
            "; the fp32 input workaround is off" if _divides_fp32 else
            " (github.com/sorryhyun/comfy-kitchen does)",
        )
    return _divides_fp32
