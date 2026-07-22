from typing import Literal, Optional

import av
import torch
import torchaudio
import torch.nn as nn
from einops import rearrange
from torio.io import StreamingMediaDecoder

from acmaudio.ext.pe_av.audio_visual_encoder import PEAudioVisual, PEAudioVisualTransform

from acmaudio.ext.autoencoder import AutoEncoderModule
from acmaudio.ext.mel_converter import get_mel_converter
from acmaudio.ext.synchformer import Synchformer
from acmaudio.model.utils.distributions import DiagonalGaussianDistribution

# Video extraction constants (must match the training-time feature extraction)
_VIDEO_FPS = 30.0
_SYNC_FPS = 25.0         # Synchformer input fps
_DURATION = 8.0
_VIDEO_N_FRAMES = int(_VIDEO_FPS * _DURATION)  # 240
_SEQ_N_CLIPS = 80        # output sequence length
_FRAMES_PER_CLIP = 3     # _VIDEO_N_FRAMES // _SEQ_N_CLIPS = 3
_CLIP_BATCH = 16         # clips processed per forward pass
_TEXT_MAX_LEN = 80       # text max length


class FeaturesUtils(nn.Module):
    """Feature extraction and decoding utilities.

    PE-AV (video + audio + text) + Synchformer for conditions,
    VAE decoder + BigVGAN v2 vocoder for waveform synthesis.
    """

    def __init__(
        self,
        *,
        tod_vae_ckpt: Optional[str] = None,
        bigvgan_vocoder_ckpt: Optional[str] = None,
        synchformer_ckpt: Optional[str] = None,
        enable_conditions: bool = True,
        mode=Literal['16k', '44k'],
        need_vae_encoder: bool = True,
        need_vocoder: bool = True,
    ):
        super().__init__()

        if enable_conditions:
            self.pe_av_model = PEAudioVisual.from_config("pe-av-large", pretrained=True)
            _transform = PEAudioVisualTransform.from_config("pe-av-large")
            # Video is processed clip-by-clip, so keep the frame transform separately;
            # the full transform is kept for audio processing.
            self.pe_av_transform = _transform
            self.pe_av_frame_transform = _transform.video_processor.frame_transform
            self.tokenizer = _transform.tokenizer
            self.pe_av_sampling_rate = _transform.audio_processor.sampling_rate
            # Cache one Resample kernel per source sample rate (kept on CPU)
            self._resamplers: dict[int, torchaudio.transforms.Resample] = {}

            self.synchformer = Synchformer()
            self.synchformer.load_state_dict(
                torch.load(synchformer_ckpt, weights_only=True, map_location='cpu'))
        else:
            self.pe_av_model = None
            self.pe_av_transform = None
            self.pe_av_frame_transform = None
            self.synchformer = None

        if tod_vae_ckpt is not None:
            self.mel_converter = get_mel_converter(mode)
            self.tod = AutoEncoderModule(vae_ckpt_path=tod_vae_ckpt,
                                         vocoder_ckpt_path=bigvgan_vocoder_ckpt,
                                         mode=mode,
                                         need_vae_encoder=need_vae_encoder,
                                         need_vocoder=need_vocoder)
        else:
            self.tod = None

    def compile(self):
        if self.pe_av_model is not None:
            self.pe_av_model = torch.compile(self.pe_av_model)
        if self.synchformer is not None:
            self.synchformer = torch.compile(self.synchformer)
        self.decode = torch.compile(self.decode)
        self.vocode = torch.compile(self.vocode)

    def train(self, mode: bool) -> None:
        return super().train(False)

    def _load_video_frames(self, video_path: str, n_frames: int = _VIDEO_N_FRAMES) -> torch.Tensor:
        """Decode a video with PyAV at 30 fps and return n_frames frames.

        For videos shorter than requested, the last frame is repeated.
        Returns: (n_frames, C, H, W) uint8 tensor
        """
        frames, next_t, dt = [], 0.0, 1.0 / _VIDEO_FPS
        max_t = n_frames / _VIDEO_FPS + 0.5
        try:
            with av.open(str(video_path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = 'AUTO'
                for packet in container.demux(stream):
                    for frame in packet.decode():
                        t = frame.time
                        if t is None or t > max_t:
                            break
                        while t >= next_t and len(frames) < n_frames:
                            frames.append(
                                torch.from_numpy(frame.to_ndarray(format='rgb24')).permute(2, 0, 1))
                            next_t += dt
                    if len(frames) >= n_frames:
                        break
        except Exception as e:
            raise RuntimeError(f'Failed to decode video {video_path}: {e}')
        if not frames:
            raise RuntimeError(f'No frames decoded from {video_path}')
        # pad short videos by repeating last frame
        while len(frames) < n_frames:
            frames.append(frames[-1])
        return torch.stack(frames[:n_frames])  # (n_frames, C, H, W)

    @torch.inference_mode()
    def measure_duration_by_frames(self, video_path: str,
                                   max_duration: float = _DURATION) -> float:
        """Measure the usable duration (seconds) from actually decodable frames.

        Uses the 25 fps Synchformer clock and truncates at max_duration.
        Based on the actual frame count, not container metadata (as in MMAudio).
        """
        n = int(_SYNC_FPS * max_duration)
        frames = self._load_sync_frames_25fps(video_path, _SYNC_FPS, n, pad=False)
        return min(max_duration, frames.shape[0] / _SYNC_FPS)

    @torch.inference_mode()
    def encode_video_with_pe_av(self, video_path: str,
                                duration: float = _DURATION) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract PE-AV video features.

        Matches the training-time extraction:
          - decode at 30 fps for `duration` seconds
          - subsample to 10 fps (frames[::3])
          - a single forward pass through the PE-AV visual transformer
            (full temporal attention)

        For duration < 8.0 the video is truncated accordingly (V = int(duration * 10)).

        Returns:
            video_seq:    (1, V, 1024) sequence features from pe_output (float16)
            video_global: (1, 1024) global feature from visual_embeds (float16)
        """
        assert self.pe_av_model is not None, 'PE-AV is not loaded'
        assert self.pe_av_frame_transform is not None, 'PE-AV frame transform is not loaded'

        seq_len = int(duration * _VIDEO_FPS / _FRAMES_PER_CLIP)     # number of 10 fps frames
        n30 = seq_len * _FRAMES_PER_CLIP                            # number of 30 fps frames

        # 1) decode + frame transform (CPU)
        raw_frames = self._load_video_frames(video_path, n_frames=n30)   # (n30, C, H, W) uint8
        frames_t = self.pe_av_frame_transform(raw_frames)                # (n30, C, H, W) float

        # 2) subsample 30 fps -> 10 fps
        frames_10fps = frames_t[::_FRAMES_PER_CLIP]                      # (seq_len, C, H, W)
        vid = frames_10fps.unsqueeze(0).to(self.device)                  # (1, seq_len, C, H, W)
        pad = torch.ones(1, frames_10fps.shape[0], dtype=torch.bool, device=self.device)

        # 3) single forward pass
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            out = self.pe_av_model(pixel_values_videos=vid, padding_mask_videos=pad)

        visual_out = out.audio_visual_output.visual_output
        video_seq = visual_out.pe_output.float().half()                  # (1, V, 1024)
        video_global = out.visual_embeds.float().half()                  # (1, 1024)

        return video_seq, video_global

    def _get_resampler(self, sr: int) -> torchaudio.transforms.Resample:
        """Cache one sinc-kaiser Resample kernel per source rate (CPU only)."""
        if sr not in self._resamplers:
            self._resamplers[sr] = torchaudio.transforms.Resample(
                sr,
                self.pe_av_sampling_rate,
                lowpass_filter_width=64,
                rolloff=0.9475937167399596,
                resampling_method='sinc_interp_kaiser',
                beta=14.769656459379492,
            )
        return self._resamplers[sr]

    @torch.inference_mode()
    def encode_ref_with_pe_av(self, audio_path: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract PE-AV sequence + global features from a reference audio.

        Returns:
            audio_seq:    (1, T, 1792) last_hidden_state (float16)
            audio_global: (1, 1024)    audio_embeds      (float16)
        """
        assert self.pe_av_model is not None, 'PE-AV is not loaded'
        audio, sr = torchaudio.load(audio_path)
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        # The PE-AV audio processor expects a 2D (channels, samples) input:
        # its reflect padding does not support 1D tensors.

        abs_max = audio.abs().max()
        audio = audio / abs_max * 0.95
        if sr != self.pe_av_sampling_rate:
            resampler = self._get_resampler(sr)
            audio = resampler(audio)

        inputs = self.pe_av_transform(audio=[audio])
        inputs = inputs.to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            outputs = self.pe_av_model(**inputs)
        audio_seq = outputs.audio_visual_output.audio_output.last_hidden_state.float().half()
        audio_global = outputs.audio_embeds.float().half()
        return audio_seq, audio_global

    @torch.inference_mode()
    def encode_sync_from_video(self, video_path: str, duration: float = 8.0) -> torch.Tensor:
        """Extract Synchformer sync features directly from a video file.

        The source is resampled straight to 25 fps with StreamingMediaDecoder,
        matching the training-time feature extraction.

        Returns:
            sync_features: (1, sync_seq_len, 768)
        """
        from torchvision.transforms import v2, InterpolationMode

        assert self.synchformer is not None, 'Synchformer is not loaded'

        n_sync_frames = int(_SYNC_FPS * duration)   # 200 for 8 s

        sync_transform = v2.Compose([
            v2.Resize(224, interpolation=InterpolationMode.BICUBIC, antialias=True),
            v2.CenterCrop(224),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

        raw_frames = self._load_sync_frames_25fps(video_path, _SYNC_FPS, n_sync_frames)
        sync_frames = sync_transform(raw_frames)                # (n_sync_frames, C, 224, 224)
        sync_frames = sync_frames.unsqueeze(0).to(self.device)  # (1, T, C, 224, 224)

        return self.encode_video_with_sync(sync_frames)  # (1, sync_seq_len, 768)

    def _load_sync_frames_25fps(self, video_path: str, fps: float, n_frames: int,
                                pad: bool = True) -> torch.Tensor:
        """Resample the source directly to the given fps -> (T, C, H, W) uint8.

        pad=True (default): pad to n_frames by repeating the last frame.
        pad=False: return only the actually decoded frames (for duration measuring).
        """
        try:
            reader = StreamingMediaDecoder(str(video_path))
            reader.add_basic_video_stream(
                frames_per_chunk=n_frames,
                frame_rate=fps,
                format='rgb24',
            )
            reader.fill_buffer()
            chunk = reader.pop_chunks()[0]   # (T, C, H, W) uint8 or None
        except Exception as e:
            raise RuntimeError(f'Failed to decode video {video_path}: {e}')
        if chunk is None or chunk.shape[0] == 0:
            raise RuntimeError(f'No frames decoded from {video_path}')
        frames = [chunk[i] for i in range(chunk.shape[0])]
        if not pad:
            return torch.stack(frames[:n_frames])  # (T<=n_frames, C, H, W)
        while len(frames) < n_frames:
            frames.append(frames[-1])
        return torch.stack(frames[:n_frames])  # (n_frames, C, H, W)

    @torch.inference_mode()
    def encode_video_with_sync(self, x: torch.Tensor, batch_size: int = -1) -> torch.Tensor:
        assert self.synchformer is not None, 'Synchformer is not loaded'
        # x: (B, T, C, H, W) H/W: 224

        b, t, c, h, w = x.shape
        assert c == 3 and h == 224 and w == 224

        # partition the video
        segment_size = 16
        step_size = 8
        num_segments = (t - segment_size) // step_size + 1
        segments = []
        for i in range(num_segments):
            segments.append(x[:, i * step_size:i * step_size + segment_size])
        x = torch.stack(segments, dim=1)  # (B, S, T, C, H, W)

        outputs = []
        if batch_size < 0:
            batch_size = b
        x = rearrange(x, 'b s t c h w -> (b s) 1 t c h w')
        for i in range(0, b * num_segments, batch_size):
            outputs.append(self.synchformer(x[i:i + batch_size]))
        x = torch.cat(outputs, dim=0)
        x = rearrange(x, '(b s) 1 t d -> b (s t) d', b=b)
        return x

    @torch.inference_mode()
    def encode_text_with_pe_av(self, text: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract PE-AV text features.

        Returns:
            text_seq:              (1, 80, 1024) last_hidden_state (float16)
            text_global:           (1, 1024)     text_embeds       (float16)
            text_key_padding_mask: (1, 80)       bool, True = padding
        """
        assert self.pe_av_model is not None, 'PE-AV is not loaded'
        encoded = self.tokenizer(
            [text],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=_TEXT_MAX_LEN,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            outputs = self.pe_av_model(input_ids=input_ids, attention_mask=attention_mask)
        text_seq = outputs.text_output.last_hidden_state.float().half()  # (1, 80, 1024)
        text_global = outputs.audio_visual_text_embeds.float().half()    # (1, 1024)
        # attention_mask: 1=valid, 0=padding -> invert for key_padding_mask convention
        text_key_padding_mask = ~attention_mask.bool()                   # (1, 80), True=padding
        return text_seq, text_global, text_key_padding_mask

    @torch.inference_mode()
    def encode_audio(self, x) -> DiagonalGaussianDistribution:
        assert self.tod is not None, 'VAE is not loaded'
        # x: (B * L)
        mel = self.mel_converter(x)
        dist = self.tod.encode(mel)

        return dist

    @torch.inference_mode()
    def vocode(self, mel: torch.Tensor) -> torch.Tensor:
        assert self.tod is not None, 'VAE is not loaded'
        return self.tod.vocode(mel)

    @torch.inference_mode()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        assert self.tod is not None, 'VAE is not loaded'
        return self.tod.decode(z.transpose(1, 2))

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype
