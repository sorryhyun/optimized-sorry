"""Whether the optimized attention can run here, and which wheel installs it.

``GET /optimized_sorry/status`` answers the frontend (``web/js/optimized_sorry.js``), which asks
when the ``attention`` knob is set to ``optimized`` and opens the install guide if the build is
missing. Nothing is installed from here.
"""

from __future__ import annotations

import importlib.metadata
import logging
import platform
import sys

import torch

from .anima import fa2 as anima_fa2

logger = logging.getLogger(__name__)

REPO = "https://github.com/sorryhyun/flash-attention-fp16"
# The latest wheel per platform. Both need torch 2.12+ on CUDA 13 (stable ABI, any CPython >= 3.10).
WHEELS = {
    "linux": f"{REPO}/releases/download/261222/flash_attn-2.8.3+sm120.261222-cp310-abi3-linux_x86_64.whl",
    "win32": f"{REPO}/releases/download/261222/flash_attn-2.8.3+sm120.261222-cp310-abi3-win_amd64.whl",
}


def fa2_loaded() -> bool:
    """The sm_120 build's ``flash_attn_f16in_func`` was imported by this process."""
    return anima_fa2.flash_attn_f16in_func is not None


def _installed_flash_attn():
    try:
        return importlib.metadata.version("flash_attn")
    except importlib.metadata.PackageNotFoundError:
        return None


def _torch_ok():
    major_minor = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
    cuda = torch.version.cuda or ""
    return major_minor >= (2, 12) and cuda.split(".")[0] == "13"


def status() -> dict:
    """``state`` is one of: ``ready`` (the build runs), ``restart`` (installed after ComfyUI
    started), ``install`` (a wheel fits this setup), ``torch`` (torch or CUDA too old for the
    wheel), ``gpu`` (not an RTX 50-series card), ``platform`` (no wheel for this OS)."""
    gpu, capability = None, None
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        capability = torch.cuda.get_device_capability(0)
    installed = _installed_flash_attn()
    wheel = WHEELS.get(sys.platform) if platform.machine().lower() in ("x86_64", "amd64") else None

    if fa2_loaded():
        state = "ready"
    elif installed and "sm120" in installed:
        state = "restart"
    elif capability is None or capability[0] != 12:
        state = "gpu"
    elif wheel is None:
        state = "platform"
    elif not _torch_ok():
        state = "torch"
    else:
        state = "install"
    return {
        "state": state,
        "gpu": gpu,
        "capability": None if capability is None else f"{capability[0]}.{capability[1]}",
        "platform": sys.platform,
        "python": platform.python_version(),
        "python_exe": sys.executable,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "flash_attn": installed,
        "per_block_accumulation": anima_fa2.per_call_s_acc(),
        "wheel": wheel,
        "repo": REPO,
    }


def register_routes():
    try:
        from aiohttp import web
        from server import PromptServer
    except ImportError:  # outside a ComfyUI server
        return
    if getattr(PromptServer, "instance", None) is None:
        return

    @PromptServer.instance.routes.get("/optimized_sorry/status")
    async def _status(_request):
        return web.json_response(status())
