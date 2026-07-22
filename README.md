# ACMAudio

**ACMAudio** is an audio-conditioned video-to-audio (AC-V2A) generation model. Given a video, a
reference audio, and/or a text prompt — each independently optional — it generates 44.1 kHz audio
that is semantically and temporally aligned with the video while resembling the reference audio.

ACMAudio conditions on the tri-modally aligned PE-AV encoders (video / audio / text) and injects
the reference audio through an expanded token stream aggregated by a Q-Former-style Adaptive Token
Resampler, mitigating Reference-Induced Desynchronization (RID).

This repository contains the **inference-only deployment build**: model weights plus the minimal
code needed to generate audio. Training and evaluation code are not included.

## Requirements

- Linux with an NVIDIA GPU (>= 24 GB VRAM recommended; peak usage is ~21 GB with the fp32
  checkpoint + PE-AV-large + Synchformer + VAE + BigVGAN v2)
- Python >= 3.11
- PyTorch >= 2.5.1 with CUDA (install first, matching your CUDA version)
- FFmpeg shared libraries v4–v7 for `torio` video/audio streaming
  (e.g. `conda install -c conda-forge 'ffmpeg<8'` or your system package manager)

## Installation

```bash
git clone <this-repo> ACMAudio
cd ACMAudio
pip install -e .
```

The PE-AV encoder code (from Meta's [Perception Models](https://github.com/facebookresearch/perception_models))
is vendored under `acmaudio/ext/pe_av/` — no separate installation is needed.

## Weights

All weights are downloaded automatically on first run:

| Weight | Source | Size | Destination |
|---|---|---|---|
| ACMAudio main checkpoint | HF Hub `inseong00/ACMAudio` | 4.7 GB | `weights/` |
| VAE (`v1-44.pth`) | MMAudio release (GitHub) | 1.2 GB | `ext_weights/` |
| Synchformer | MMAudio release (GitHub) | 0.95 GB | `ext_weights/` |
| PE-AV (`facebook/pe-av-large`) | HF Hub (auto) | several GB | HF cache |
| BigVGAN v2 44 kHz | HF Hub `nvidia/bigvgan_v2_44khz_128band_512x` (auto) | ~0.5 GB | HF cache |

> **Note:** the `inseong00/ACMAudio` repo is currently **private**. Until it is public, either set
> `HF_TOKEN`, run `huggingface-cli login`, or pass a local checkpoint with
> `--weights /path/to/ACMAudio_Final_300k_peav_norm_ema_final.pth`.

Weight directories can be relocated with the `ACMAUDIO_WEIGHTS_DIR` and
`ACMAUDIO_EXT_WEIGHTS_DIR` environment variables.

## Usage (CLI)

```bash
# text-to-audio
python cli.py --prompt "a dog barking"

# video-to-audio with a reference audio (timbre/style conditioning)
python cli.py --video clip.mp4 --ref_audio ref.wav

# video-only (duration is clamped to the actual video length)
python cli.py --video clip.mp4
```

Outputs are written to `./output/` as `.flac` (and, when a video is given, an `.mp4` with the
generated audio muxed in).

Main options:

| Flag | Default | Description |
|---|---|---|
| `--video` | – | input video (PE-AV video + Synchformer sync conditions) |
| `--ref_audio` | – | reference audio (PE-AV audio condition) |
| `--prompt` | – | text condition |
| `--duration` | 8.0 | generation length in seconds (model trained at 8 s) |
| `--num_steps` | 25 | flow-matching ODE steps |
| `--cfg_strength` | 4.5 | classifier-free guidance strength |
| `--seed` | 42 | random seed |
| `--weights` | auto | local checkpoint path (skips the HF download) |
| `--output` | `./output` | output directory |

## Model summary

- 1.1 B-parameter MMDiT/DiT stack trained with rectified flow matching
- Generates up to 8 s of 44.1 kHz audio per clip
- Conditions: video (PE-AV + Synchformer), reference audio (PE-AV audio), text (PE-AV text) —
  all optional; absent conditions use learned null tokens

## Acknowledgements

- [MMAudio](https://github.com/hkchengrex/MMAudio) — base architecture, VAE and Synchformer weights
- [Perception Models (PE-AV)](https://github.com/facebookresearch/perception_models) — tri-modal
  encoders (vendored under `acmaudio/ext/pe_av/`, see `LICENSE.PE`)
- [BigVGAN](https://github.com/NVIDIA/BigVGAN) — 44 kHz vocoder
- [Synchformer](https://github.com/v-iashin/Synchformer) — audio-visual synchronization features
