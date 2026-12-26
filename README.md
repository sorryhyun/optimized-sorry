# Optimized Sorry

One place for the speed and precision settings of Anima and MOSS-Image in ComfyUI:

- `torch.compile` per DiT block (inductor), always on. The first sample compiles, later ones
  run faster. Without a C++ compiler (MSVC `cl.exe` on Windows) the blocks stay eager.
- **attention**: `optimized` runs the blocks' attention on the RTX 50-series FlashAttention
  build ([flash-attention-fp16](https://github.com/sorryhyun/flash-attention-fp16), sm_120,
  `flash_attn_f16in_func`) with fp16 accumulation and anima_lora's per-block QKᵀ table;
  `default` runs the attention ComfyUI was launched with. The knob starts on `optimized` where
  the build is installed and on `default` elsewhere. Picking `optimized` without it opens a
  guide with the wheel for this setup and the command that installs it into ComfyUI's Python
  (Linux x86_64 and Windows x64; torch 2.12+ on CUDA 13); nothing is installed for you.

The fp32 residual stream is always on: the stream, modulation, norms, embedders and head run
in fp32 around the block GEMMs (fp16, bf16, INT8 or fp8), and so does Anima's text adapter, which
runs once a prompt. A seed renders differently from a bf16 stream. It needs ComfyUI's own
MOSS-Image model; the moss-image node's DiT keeps its own.

On Anima without INT8, `optimized` attention also moves the block GEMMs and the attention's output
from bf16 to fp16, where the wheel can write fp16 (`261222` on). They still accumulate in fp32, so
the time stays the same and the prediction sits closer to fp32. The loader holds the weights in
fp16, and a LoRA after it is merged into those; behind another loader the node changes only what
the blocks compute in, and a LoRA stays rounded to that model's bf16 weights. `--bf16-unet` keeps
bf16. ComfyUI's `--fast fp16_accumulation` makes these fp16 blocks faster and takes most of the
precision back.

MOSS-Image does the same behind any loader, INT8 included: its kernels then take and give fp16. An
isolated reference image keeps a bf16 stream, which can come near fp16's largest value.
On an INT8 MOSS-Image Base the kernels also round their inputs less a mean calibrated for each layer
(`moss/channel_mean.safetensors`, 4 MB), and add its product with the layer's weights back; it is
computed in under a second a load. Blocks that stay eager have it on every layer but `ffn_down`. SFT
and other checkpoints go without it.

Merging a LoRA into INT8 weights rounds them to INT8 again and loses much of a GPTQ file's accuracy.
The Optimized Sorry node takes the LoRAs of the loaders before it back out of an INT8 MOSS-Image's
merge and runs them beside the weights, so put it after them. LoKr, LoHa and DoRA are merged as before,
and so is any LoRA added after the loader node alone.

Both nodes take an optional **vae** and give it back. The Qwen-Image VAE, which Anima uses, comes
out in fp16 instead of ComfyUI's bf16, closer to an fp32 decode at the same speed; connect the
node's VAE output to VAE Decode. The FLUX.2 VAE, which MOSS-Image uses, comes out in fp16 where the
moss-image node's loaders hold it in fp32: 77 dB from the fp32 decode, 112 ms against 257 and 0.65 GiB
against 2.9 at 1 MP. ComfyUI's Load VAE already runs that one in fp16. Any other VAE passes through.

The model is detected from its DiT. Any other DiT with a block list gets the per-block compile
only.

## Nodes

| Node | In | Out | Use |
|---|---|---|---|
| Load Diffusion Model (Optimized Sorry) | a file in `models/diffusion_models/` (its weights load in the dtype the file holds: fp16, bf16, fp8 or INT8; an unquantized Anima in fp16, above) | MODEL, VAE | in place of Load Diffusion Model |
| Optimized Sorry | MODEL, optional VAE | MODEL, VAE | after any loader and the LoRA / adapter nodes, before the sampler |

Both apply them in one order: stream, FA2, then compile.

On Anima, an INT8 file's block linears get an fp32 input to their int8 kernels, as Anima INT8
Loader does: stock comfy-kitchen rounds the activation's division to bf16 (comfy-kitchen#289).
With the [comfy-kitchen fork](https://github.com/sorryhyun/comfy-kitchen) (`0.2.43+anima.*`),
which divides in fp32, a probe on the first run finds the same output from a bf16 input and the
extra fp32 copy is skipped. The console says which kitchen it found.

## Other nodes with the same settings

The Anima Adapter Loader (`stream`, `fa2_fp16`), Anima Block Compile, the MOSS-Image Loader
(`stream`, `fa2_fp16`), MOSS-Image fp32 Stream / FA2 fp16 and KSampler (Spectrum for MOSS)
(`compile`) keep theirs. Running both is harmless: the stream patch shares its keys with
theirs, so a second one replaces the first; a second FA2 override takes the calls first and
passes the rest to the one before it; a second compile replaces the first.

## Sources

`anima/stream.py` and `anima/fa2.py` are copies of ComfyUI-Anima_lora-Adapter 3.17.0, with the
fp16 compute dtype and the fp32 text adapter added here;
`moss/stream.py` and `moss/fa2.py` of ComfyUI-MOSS-Toolkit 0.17.1, with the fp16 blocks added;
`moss/int8.py` and its means of [anima_lora](https://github.com/sorryhyun/anima_lora); `block_compile.py` takes
the Anima path from ComfyUI-Anima-BlockCompile 0.1.0 and the MOSS path from
ComfyUI-Spectrum-KSampler 2.15.0.
