# ACMAudio

**ACMAudio: Navigating Reference-Induced Desynchronization in Audio-Conditioned Video-to-Audio Generation**
*AAAI 2027*

[![Paper](https://img.shields.io/badge/arXiv-2612.10648-b31b1b.svg)](https://arxiv.org/abs/2612.10648)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://inseong00.github.io/ACMAudio/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-inseong00%2FACMAudio-yellow)](https://huggingface.co/inseong00/ACMAudio)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Weights License: CC BY-NC 4.0](https://img.shields.io/badge/Weights-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

**ACMAudio** is an audio-conditioned video-to-audio (AC-V2A) generation model. Given a video and a
*reference audio* (plus an optional text prompt — every condition is independently optional), it
generates 44.1 kHz audio whose sound events stay synchronized with the video while resembling the
character (e.g., timbre) of the reference — i.e., dubbing the video with a sound like the reference.

Injecting a reference audio tends to pull existing V2A models off the visual timing, a failure mode
we call **Reference-Induced Desynchronization (RID)**. ACMAudio conditions on the tri-modally
aligned PE-AV encoders (video / audio / text) and injects the reference audio through an expanded
token stream aggregated by a Q-Former-style **Adaptive Token Resampler**, mitigating RID.

This repository contains the **inference code**. Training and evaluation code are not included.

## Requirements

- Linux with an NVIDIA GPU (>= 24 GB VRAM recommended; peak usage is ~21 GB)
- Python >= 3.11
- PyTorch >= 2.5.1 with CUDA
- FFmpeg shared libraries v4–v7 (used by `torio` for video/audio streaming)

## Installation

```bash
git clone https://github.com/inseong00/ACMAudio.git
cd ACMAudio

conda create -n acmaudio python=3.11 -y
conda activate acmaudio

# 1) PyTorch — pick the build matching your CUDA version (https://pytorch.org).
#    torchaudio must be < 2.9 (torio, used for video I/O, was removed in 2.9). Tested with 2.7.0.
pip install torch==2.7.0 torchaudio==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126

# 2) FFmpeg shared libraries (skip if your system already has FFmpeg 4–7)
conda install -c conda-forge 'ffmpeg<8' -y

# 3) ACMAudio
pip install -e .
```

The PE-AV encoder code (from Meta's [Perception Models](https://github.com/facebookresearch/perception_models))
is vendored under `acmaudio/ext/pe_av/` — no separate installation is needed.

## Weights

All weights are downloaded automatically on first run:

| Weight | Source | Size | Destination |
|---|---|---|---|
| ACMAudio checkpoint | 🤗 [`inseong00/ACMAudio`](https://huggingface.co/inseong00/ACMAudio) | 4.7 GB | `weights/` |
| VAE (`v1-44.pth`) | [MMAudio](https://github.com/hkchengrex/MMAudio) release | 1.2 GB | `ext_weights/` |
| Synchformer | [MMAudio](https://github.com/hkchengrex/MMAudio) release | 0.95 GB | `ext_weights/` |
| PE-AV (`facebook/pe-av-large`) | 🤗 Hub | several GB | HF cache |
| BigVGAN v2 44 kHz | 🤗 `nvidia/bigvgan_v2_44khz_128band_512x` | ~0.5 GB | HF cache |

Weight directories can be relocated with the `ACMAUDIO_WEIGHTS_DIR` and
`ACMAUDIO_EXT_WEIGHTS_DIR` environment variables. To use a manually downloaded checkpoint, pass
`--weights /path/to/ACMAudio_Final_300k_peav_norm_ema_final.pth`.

## Usage

```bash
# video + reference audio (the AC-V2A setting from the paper)
python cli.py --video clip.mp4 --ref_audio ref.wav

# video + reference audio + text prompt
python cli.py --video clip.mp4 --ref_audio ref.wav --prompt "a dog barking"

# video only (standard V2A)
python cli.py --video clip.mp4

# text only (T2A)
python cli.py --prompt "a dog barking"
```

Outputs are written to `./output/` as `.flac` and, when a video is given, an `.mp4` with the
generated audio muxed in.

**Duration.** **8 s is recommended** — it is the clip length the model was trained on and the
default. Other lengths (down to a minimum of 0.64 s, e.g. `--duration 4` or `--duration 14`) also
run, but quality and synchronization may vary away from 8 s. When a video is given, the
generation length is `min(--duration, video length)`, so longer videos are trimmed to the first
`--duration` seconds.

| Flag | Default | Description |
|---|---|---|
| `--video` | – | input video (PE-AV video + Synchformer sync conditions) |
| `--ref_audio` | – | reference audio (PE-AV audio condition) |
| `--prompt` | – | text condition |
| `--duration` | 8.0 | generation length in seconds (8 s recommended; min 0.64 s) |
| `--num_steps` | 25 | flow-matching ODE steps |
| `--cfg_strength` | 4.5 | classifier-free guidance strength |
| `--seed` | 42 | random seed |
| `--weights` | auto | local checkpoint path (skips the HF download) |
| `--output` | `./output` | output directory |
| `--output_name` | auto | output file stem |

### Python API

```python
from pathlib import Path
from acmaudio.inference import load_models, generate, save_outputs

net, feature_utils = load_models()          # load once, reuse for many clips
audio, duration, seq_cfg, _ = generate(
    net, feature_utils,
    video_path=Path('clip.mp4'), ref_audio_path=Path('ref.wav'), prompt='')
save_outputs(audio, seq_cfg, Path('output'), 'clip', video_path=Path('clip.mp4'), duration=duration)
```

## Model summary

- 1.1 B-parameter MMDiT/DiT stack trained with rectified flow matching
- Generates 44.1 kHz audio; trained on 8 s clips (8 s recommended)
- Conditions: video (PE-AV + Synchformer), reference audio (PE-AV audio), text (PE-AV text) —
  all optional; absent conditions use learned null tokens

## License

- **Code**: [MIT](LICENSE).
- **Model weights** (`inseong00/ACMAudio`): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) —
  non-commercial use only. The model also relies on MMAudio's VAE and Synchformer weights, which are
  released under CC BY-NC 4.0.
- Vendored third-party code keeps its original license: BigVGAN v2 (MIT), Synchformer (MIT),
  PE-AV (Apache-2.0). See the license files in each `acmaudio/ext/*` directory.

## Citation

```bibtex
@misc{lee2026acmaudionavigatingreferenceinduceddesynchronization,
  title         = {ACMAudio: Navigating Reference-Induced Desynchronization in Audio-Conditioned Video-to-Audio Generation},
  author        = {Insung Lee and Minsu Kang and Taeyoung Jeong and HaeJun Yoo and Namhyun Cho and Du-Seong Chang and Myoung-Wan Koo},
  year          = {2026},
  eprint        = {2612.10648},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2612.10648}
}
```

## Acknowledgements

- [MMAudio](https://github.com/hkchengrex/MMAudio) — base architecture, VAE and Synchformer weights
- [Perception Models (PE-AV)](https://github.com/facebookresearch/perception_models) — tri-modal encoders
- [BigVGAN](https://github.com/NVIDIA/BigVGAN) — 44 kHz vocoder
- [Synchformer](https://github.com/v-iashin/Synchformer) — audio-visual synchronization features
