"""ACMAudio single-sample inference.

Shared by the CLI (cli.py) and any future demo front-end. Ported from the
training repo's run.py, with hydra replaced by acmaudio.config.InferenceConfig.

The three conditions (video / reference audio / text) are all independently
optional; a missing condition is replaced by the learned null tokens.
"""
import logging
import time
from pathlib import Path

import torch
import torchaudio

from acmaudio.config import InferenceConfig
from acmaudio.model.flow_matching import FlowMatching
from acmaudio.model.networks import ACMAudio, get_my_acmaudio
from acmaudio.model.sequence_config import SequenceConfig
from acmaudio.model.utils.features_utils import FeaturesUtils
from acmaudio.utils.download_utils import download_ext_weights, get_main_checkpoint
from acmaudio.utils.video_joiner import merge_audio_into_video

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

log = logging.getLogger(__name__)

_MIN_DURATION = 16 / 25.0  # one Synchformer segment (16 frames @ 25 fps)


def _sync_now() -> float:
    """Synchronize CUDA before reading the clock (for accurate timings)."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def load_models(weights_path: Path | None = None,
                device: str = 'cuda',
                cfg: InferenceConfig = InferenceConfig()) -> tuple[ACMAudio, FeaturesUtils]:
    """Load the ACMAudio network and the feature extractor once (reusable).

    Missing weights are downloaded automatically: VAE/Synchformer from the
    MMAudio release, the main checkpoint from HuggingFace Hub (unless
    weights_path points to a local file). PE-AV and BigVGAN v2 are fetched
    from HuggingFace by their own loaders.
    """
    download_ext_weights()
    ckpt_path = get_main_checkpoint(weights_path)

    t_load0 = _sync_now()
    net: ACMAudio = get_my_acmaudio(cfg.model,
                                    ref_seq_len=cfg.ref_seq_len,
                                    text_seq_len=cfg.text_seq_len,
                                    repa_depth=cfg.repa_depth).to(device).eval()
    net.load_weights(torch.load(ckpt_path, map_location=device, weights_only=True))
    log.info(f'Model loaded from {ckpt_path}')

    feature_utils = FeaturesUtils(
        tod_vae_ckpt=str(cfg.vae_ckpt),
        synchformer_ckpt=str(cfg.synchformer_ckpt),
        enable_conditions=True,  # raw file inputs -> load PE-AV/Synchformer
        mode=cfg.mode,
        need_vae_encoder=False,
    ).to(device).eval()
    t_load1 = _sync_now()
    log.info(f'[time] model + feature extractor load: {t_load1 - t_load0:.2f}s')
    return net, feature_utils


@torch.inference_mode()
def generate(net: ACMAudio, feature_utils: FeaturesUtils, *,
             video_path: Path | None = None, ref_audio_path: Path | None = None,
             prompt: str = '', duration: float = 8.0,
             num_steps: int | None = None, cfg_strength: float | None = None,
             seed: int = 42, device: str = 'cuda',
             cfg: InferenceConfig = InferenceConfig()):
    """Run single-sample inference.

    Returns:
        audio:    (channels, samples) float CPU tensor
        duration: actual duration in seconds (clamped to the video length)
        seq_cfg:  SequenceConfig
        timings:  dict with extract/sampling/decode/total seconds
    """
    num_steps = num_steps if num_steps is not None else cfg.num_steps
    cfg_strength = cfg_strength if cfg_strength is not None else cfg.cfg_strength

    # -- Duration / sequence lengths -----------------------------------------
    t_ext0 = _sync_now()
    if video_path is not None:
        # Measure the usable length from actually decodable frames, then clamp.
        duration = feature_utils.measure_duration_by_frames(str(video_path),
                                                            max_duration=duration)
        log.info(f'Video {video_path} -> clamped duration={duration:.3f}s')
    # The sync stream (real or null tokens) is built from 16-frame segments at 25 fps,
    # so every mode needs at least one segment (0.64 s).
    if duration < _MIN_DURATION:
        src = 'usable video length' if video_path is not None else 'duration'
        raise ValueError(
            f'ACMAudio needs at least {_MIN_DURATION:.2f}s of audio to generate '
            f'(got {src} {duration:.2f}s). Use a longer video or a larger --duration.')

    seq_cfg = SequenceConfig(duration=duration, sampling_rate=cfg.sampling_rate,
                             spectrogram_frame_rate=cfg.spectrogram_frame_rate)
    net.update_seq_lengths(seq_cfg.latent_seq_len, seq_cfg.video_seq_len,
                           seq_cfg.sync_seq_len)

    rng = torch.Generator(device=device).manual_seed(seed)
    fm = FlowMatching(cfg.min_sigma, inference_mode=cfg.method, num_steps=num_steps)

    with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
        # -- Conditions: extract or use null tokens ----------------------------
        if video_path is not None:
            video_f, video_f_c = feature_utils.encode_video_with_pe_av(
                str(video_path), duration=duration)
            sync_f = feature_utils.encode_sync_from_video(str(video_path), duration=duration)
            video_f = video_f.float()
            video_f_c = video_f_c.float()
            sync_f = sync_f.float()
        else:
            video_f = net.get_empty_video_sequence(1)
            sync_f = net.get_empty_sync_sequence(1)
            video_f_c = net.empty_video_cond_feat
            log.info('No video — null video/sync condition')

        ref_seq_in_len_max = net._ref_seq_in_len_max  # 200 (25 fps * 8 s)
        if ref_audio_path is not None:
            # encode_ref_with_pe_av -> (1, T, 1792), (1, 1024). T = actual ref length.
            ref_seq, ref_f_c = feature_utils.encode_ref_with_pe_av(str(ref_audio_path))
            # Pad/truncate to ref_seq_in_len_max (as in training) and build the mask.
            T = ref_seq.shape[1]
            if T > ref_seq_in_len_max:
                ref_seq = ref_seq[:, :ref_seq_in_len_max]
                T = ref_seq_in_len_max
            ref_kpm = torch.zeros(1, ref_seq_in_len_max, dtype=torch.bool,
                                  device=device)  # False = valid
            if T < ref_seq_in_len_max:
                pad = torch.zeros(1, ref_seq_in_len_max - T, ref_seq.shape[2],
                                  dtype=ref_seq.dtype, device=device)
                ref_seq = torch.cat([ref_seq, pad], dim=1)
                ref_kpm[:, T:] = True  # padding positions
            ref_f = ref_seq.to(device).float()
            ref_f_c = ref_f_c.to(device).float()
            log.info(f'Reference audio: {ref_audio_path} (valid_len={T}/{ref_seq_in_len_max})')
        else:
            ref_f = net.get_empty_ref_sequence(1)  # null tokens
            ref_f_c = net.empty_ref_cond_feat
            ref_kpm = None  # all null tokens -> no mask needed
            log.info('No ref_audio — null ref condition')

        if prompt:
            text_f, text_f_c, text_kpm = feature_utils.encode_text_with_pe_av(prompt)
            text_f = text_f.float()
            text_f_c = text_f_c.float()
            log.info(f'Prompt: {prompt}')
        else:
            text_f = net.get_empty_text_sequence(1)
            text_f_c = net.empty_text_cond_feat
            text_kpm = None
            log.info('No prompt — null text condition')

        t_ext1 = _sync_now()

        # -- CFG ODE sampling ---------------------------------------------------
        x0 = torch.empty(1, seq_cfg.latent_seq_len, net.latent_dim,
                         device=device).normal_(generator=rng)
        conditions = net.preprocess_conditions(video_f, sync_f, ref_f, video_f_c, ref_f_c,
                                               text_f, text_f_c, ref_kpm, text_kpm)
        empty_conditions = net.get_empty_conditions(1)
        cfg_ode = lambda t, x: net.ode_wrapper(t, x, conditions, empty_conditions, cfg_strength)
        x1_hat = fm.to_data(cfg_ode, x0)
        x1_hat = net.unnormalize(x1_hat)
        t_smp1 = _sync_now()

        # -- Decode + vocode ------------------------------------------------------
        mel = feature_utils.decode(x1_hat)
        audio = feature_utils.vocode(mel).float().cpu()[0]  # (channels, samples)
    t_dec1 = _sync_now()

    timings = {'extract': t_ext1 - t_ext0, 'sampling': t_smp1 - t_ext1,
               'decode': t_dec1 - t_smp1, 'total': t_dec1 - t_ext0}
    log.info('[time] feature extraction: %.2fs | sampling(%d steps): %.2fs | '
             'decode+vocode: %.2fs | inference total: %.2fs',
             timings['extract'], num_steps, timings['sampling'], timings['decode'],
             timings['total'])
    return audio, duration, seq_cfg, timings


def save_outputs(audio: torch.Tensor, seq_cfg: SequenceConfig, output_dir: Path, stem: str, *,
                 video_path: Path | None = None, duration: float = 8.0):
    """Save audio as .flac; if a video was given, also mux it into an .mp4.

    Returns: (flac_path, mp4_path_or_None)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f'{stem}.flac'
    torchaudio.save(str(save_path), audio, seq_cfg.sampling_rate)
    log.info(f'Audio saved to {save_path}  ({duration:.2f}s @ {seq_cfg.sampling_rate}Hz)')

    video_save_path = None
    if video_path is not None:
        video_save_path = output_dir / f'{stem}.mp4'
        # merge_audio_into_video expects (num_samples, num_channels)
        merge_audio_into_video(str(video_path), str(video_save_path),
                               audio.transpose(0, 1).contiguous(),
                               seq_cfg.sampling_rate, duration)
        log.info(f'Video saved to {video_save_path}')
    return save_path, video_save_path
