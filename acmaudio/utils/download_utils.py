"""Weight download helpers for the ACMAudio deployment build.

- External module weights (VAE, Synchformer) come from the MMAudio release
  and are verified by md5.
- The main ACMAudio checkpoint comes from HuggingFace Hub; while the repo is
  private a token is required (HF_TOKEN or `huggingface-cli login`), or pass
  a local path via --weights.
- PE-AV (facebook/pe-av-large) and BigVGAN v2 (nvidia/bigvgan_v2_44khz_128band_512x)
  are downloaded automatically by their own loaders on first use.
"""
import hashlib
import logging
import os
from pathlib import Path

import requests
from tqdm import tqdm

from acmaudio.config import (EXT_WEIGHTS_DIR, MAIN_CKPT_FILENAME, MAIN_CKPT_HF_REPO,
                             WEIGHTS_DIR)

log = logging.getLogger(__name__)

EXT_LINKS = [
    {
        'name': 'v1-44.pth',
        'url': 'https://github.com/hkchengrex/MMAudio/releases/download/v0.1/v1-44.pth',
        'md5': 'fab020275fa44c6589820ce025191600',
    },
    {
        'name': 'synchformer_state_dict.pth',
        'url': 'https://github.com/hkchengrex/MMAudio/releases/download/v0.1/'
               'synchformer_state_dict.pth',
        'md5': '5b2f5594b0730f70e41e549b7c94390c',
    },
]


def _md5(path: Path) -> str:
    hasher = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def _download_file(url: str, target: Path) -> None:
    log.info(f'Downloading {url} -> {target}')
    r = requests.get(url, stream=True)
    r.raise_for_status()
    total_size = int(r.headers.get('content-length', 0))
    with tqdm(total=total_size, unit='iB', unit_scale=True) as t, open(target, 'wb') as f:
        for data in r.iter_content(1024 * 64):
            t.update(len(data))
            f.write(data)
    if total_size != 0 and target.stat().st_size != total_size:
        raise RuntimeError(f'Error while downloading {target.name}')


def download_ext_weights(ext_dir: Path = EXT_WEIGHTS_DIR) -> None:
    """Ensure VAE + Synchformer weights exist in ext_dir (md5-verified)."""
    ext_dir.mkdir(parents=True, exist_ok=True)
    for link in EXT_LINKS:
        target = ext_dir / link['name']
        if target.exists() and _md5(target) == link['md5']:
            continue
        _download_file(link['url'], target)
        if _md5(target) != link['md5']:
            raise RuntimeError(f'md5 mismatch for {target.name} after download')


def get_main_checkpoint(local_path: Path | None = None) -> Path:
    """Resolve the main ACMAudio checkpoint, downloading from HF Hub if needed."""
    if local_path is not None:
        local_path = Path(local_path).expanduser()
        if not local_path.exists():
            raise FileNotFoundError(f'Checkpoint not found: {local_path}')
        return local_path

    cached = WEIGHTS_DIR / MAIN_CKPT_FILENAME
    if cached.exists():
        return cached

    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(repo_id=MAIN_CKPT_HF_REPO,
                               filename=MAIN_CKPT_FILENAME,
                               local_dir=WEIGHTS_DIR,
                               token=os.environ.get('HF_TOKEN'))
        return Path(path)
    except Exception as e:
        raise RuntimeError(
            f'Failed to download the ACMAudio checkpoint from '
            f'https://huggingface.co/{MAIN_CKPT_HF_REPO} (the repo may be private). '
            f'Either set the HF_TOKEN environment variable, run `huggingface-cli login`, '
            f'or pass a local checkpoint with --weights /path/to/{MAIN_CKPT_FILENAME}.'
        ) from e
