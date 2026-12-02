"""ACMAudio inference CLI.

Examples:
    # text-to-audio
    python cli.py --prompt "a dog barking"

    # video-to-audio with a reference audio (timbre/style conditioning)
    python cli.py --video clip.mp4 --ref_audio ref.wav

    # video-only (duration is clamped to the actual video length)
    python cli.py --video clip.mp4

The main checkpoint is downloaded from HuggingFace Hub on first run
unless --weights is given.
"""
import argparse
import logging
from pathlib import Path

import torch

from acmaudio.inference import generate, load_models, save_outputs

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger(__name__)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description='ACMAudio single-sample inference')
    parser.add_argument('--weights', type=Path, default=None,
                        help='local checkpoint (.pth); default: auto-download from HF Hub')
    parser.add_argument('--video', type=Path, default=None,
                        help='video file (PE-AV video + Synchformer sync conditions)')
    parser.add_argument('--ref_audio', type=Path, default=None,
                        help='reference audio file (PE-AV audio condition)')
    parser.add_argument('--prompt', type=str, default='', help='text condition')
    parser.add_argument('--duration', type=float, default=8.0,
                        help='generation length in seconds; 8 s recommended, min 0.64 s '
                             '(clamped to video length)')
    parser.add_argument('--num_steps', type=int, default=None,
                        help='ODE steps (default: 25)')
    parser.add_argument('--cfg_strength', type=float, default=None,
                        help='classifier-free guidance strength (default: 4.5)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=Path('./output'))
    parser.add_argument('--output_name', type=str, default=None,
                        help='override the output file stem')
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for ACMAudio inference')
    device = 'cuda'

    output_dir: Path = args.output.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    video_path = args.video.expanduser() if args.video else None
    ref_audio_path = args.ref_audio.expanduser() if args.ref_audio else None
    prompt = args.prompt
    if video_path is None and ref_audio_path is None and not prompt:
        log.warning('No condition provided (video/ref_audio/prompt) — '
                    'unconditional generation.')

    net, feature_utils = load_models(args.weights, device)

    audio, duration, seq_cfg, _ = generate(
        net, feature_utils,
        video_path=video_path, ref_audio_path=ref_audio_path, prompt=prompt,
        duration=args.duration, num_steps=args.num_steps, cfg_strength=args.cfg_strength,
        seed=args.seed, device=device)

    # -- Output file stem -----------------------------------------------------
    if args.output_name:
        stem = args.output_name
    elif video_path is not None:
        stem = video_path.stem
    elif ref_audio_path is not None:
        stem = ref_audio_path.stem
    elif prompt:
        stem = prompt.replace(' ', '_').replace('/', '_').replace('.', '')
    else:
        stem = 'output'

    save_outputs(audio, seq_cfg, output_dir, stem, video_path=video_path, duration=duration)
    log.info('Peak GPU memory: %.2f GB', torch.cuda.max_memory_allocated() / (2**30))


if __name__ == '__main__':
    main()
