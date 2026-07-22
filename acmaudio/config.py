"""Inference configuration for ACMAudio (deployment build).

Replaces the training repo's hydra config with hardcoded defaults.
Only the values actually consumed on the inference path are kept.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Weight directories (overridable via environment variables).
WEIGHTS_DIR = Path(os.environ.get('ACMAUDIO_WEIGHTS_DIR', REPO_ROOT / 'weights'))
EXT_WEIGHTS_DIR = Path(os.environ.get('ACMAUDIO_EXT_WEIGHTS_DIR', REPO_ROOT / 'ext_weights'))

# Main checkpoint on HuggingFace Hub (private until public release — needs a token).
MAIN_CKPT_HF_REPO = 'inseong00/ACMAudio'
MAIN_CKPT_FILENAME = 'ACMAudio_Final_300k_peav_norm_ema_final.pth'


@dataclass(frozen=True)
class InferenceConfig:
    # Model architecture (must match the released checkpoint — strict state_dict load).
    model: str = 'large_44k'
    ref_seq_len: int = 32
    text_seq_len: int = 32
    repa_depth: int = 3

    # Flow-matching sampling.
    min_sigma: float = 0.0
    method: str = 'euler'
    num_steps: int = 25
    cfg_strength: float = 4.5

    # Audio format.
    duration: float = 8.0
    sampling_rate: int = 44100
    spectrogram_frame_rate: int = 512
    mode: str = '44k'

    # External module checkpoints (auto-downloaded by download_utils).
    vae_ckpt: Path = field(default_factory=lambda: EXT_WEIGHTS_DIR / 'v1-44.pth')
    synchformer_ckpt: Path = field(
        default_factory=lambda: EXT_WEIGHTS_DIR / 'synchformer_state_dict.pth')
