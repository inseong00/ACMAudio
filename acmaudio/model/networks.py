import logging
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from acmaudio.ext.rotary_embeddings import compute_rope_rotations
from acmaudio.model.embeddings import TimestepEmbedder
from acmaudio.model.low_level import MLP, ChannelLastConv1d, ConvMLP
from acmaudio.model.transformer_layers import (FinalBlock, JointBlock, MMDitSingleBlock)
from acmaudio.model.seq_qformer import SeqQFormer

log = logging.getLogger()


@dataclass
class PreprocessedConditions:
    video_f: torch.Tensor    # PE-AV video sequence features (B, video_seq_len, D)
    sync_f: torch.Tensor     # Synchformer features
    ref_f: torch.Tensor      # PE-AV ref audio sequence (B, ref_seq_len, D)
    video_f_c: torch.Tensor  # PE-AV video global feature (B, D)
    ref_f_c: torch.Tensor    # PE-AV ref audio global feature (B, D)
    text_f: torch.Tensor     # PE-AV text sequence features (B, text_seq_len, D)
    text_f_c: torch.Tensor   # PE-AV text global feature (B, D)
    # REPA target (training only)
    gt_f_c: Optional[torch.Tensor] = None


# Partially from https://github.com/hkchengrex/MMAudio
class ACMAudio(nn.Module):
    """MMAudio-style MMDiT/DiT stack with PE-AV conditioning and a
    reference-audio stream aggregated by a Q-Former-style resampler."""

    def __init__(self,
                 *,
                 latent_dim: int,
                 video_seq_dim: int,   # PE-AV video sequence dim (pe_output, 1024)
                 video_dim: int,       # PE-AV video global dim (visual_embeds, 1024)
                 sync_dim: int,
                 ref_dim: int,         # PE-AV ref audio global dim (1024)
                 ref_seq_dim: int,     # PE-AV ref audio sequence dim (last_hidden_state, 1792)
                 hidden_dim: int,
                 depth: int,
                 fused_depth: int,
                 num_heads: int,
                 mlp_ratio: float = 4.0,
                 latent_seq_len: int,
                 video_seq_len: int,   # 80 = 10 fps * 8 s
                 sync_seq_len: int,
                 ref_seq_len: int,     # number of resampled ref tokens
                 ref_seq_in_len_max: int = 200,  # max ref input length (25 fps * 8 s)
                 latent_mean: Optional[torch.Tensor] = None,
                 latent_std: Optional[torch.Tensor] = None,
                 text_seq_dim: int = 1024,
                 text_dim: int = 1024,
                 text_seq_len: int = 32,
                 # REPA (training only): index of the fused block whose latent is aligned;
                 # the projection head must stay so the released checkpoint loads strictly.
                 repa_depth: int = 3,) -> None:
        super().__init__()

        self.latent_dim = latent_dim
        self._latent_seq_len = latent_seq_len
        self._video_seq_len = video_seq_len
        self._sync_seq_len = sync_seq_len
        self._ref_seq_len = ref_seq_len
        self._ref_seq_in_len_max = ref_seq_in_len_max
        self._text_seq_len = text_seq_len
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        self.repa_depth = repa_depth
        self.audio_input_proj = nn.Sequential(
            ChannelLastConv1d(latent_dim, hidden_dim, kernel_size=7, padding=3),
            nn.SiLU(),
            ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=7, padding=3),
        )

        self.video_input_proj = nn.Sequential(
            nn.Linear(video_seq_dim, hidden_dim),
            nn.SiLU(),
            ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
        )

        self.sync_input_proj = nn.Sequential(
            ChannelLastConv1d(sync_dim, hidden_dim, kernel_size=7, padding=3),
            nn.SiLU(),
            ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
        )

        # Adaptive Token Resamplers: (B, T, seq_dim) -> (B, num_queries, D)
        self.ref_seq_encoder = SeqQFormer(
            seq_dim=ref_seq_dim, hidden_dim=hidden_dim, num_queries=ref_seq_len,
            num_heads=num_heads)
        self.text_seq_encoder = SeqQFormer(
            seq_dim=text_seq_dim, hidden_dim=hidden_dim, num_queries=text_seq_len,
            num_heads=num_heads)

        self.video_cond_proj = nn.Linear(video_dim, hidden_dim)
        self.ref_cond_proj = nn.Linear(ref_dim, hidden_dim)
        self.text_cond_proj = nn.Linear(text_dim, hidden_dim)
        self.global_cond_mlp = MLP(hidden_dim, hidden_dim * 4)

        # REPA projection head (training only; kept for strict checkpoint load)
        self.repa_latent_proj = nn.Sequential(
            nn.Linear(hidden_dim, ref_dim),
            nn.LayerNorm(ref_dim),
            nn.SiLU()
        )

        # each synchformer output segment has 8 feature frames
        self.sync_pos_emb = nn.Parameter(torch.zeros((1, 1, 8, sync_dim)))

        self.final_layer = FinalBlock(hidden_dim, latent_dim)

        self.t_embed = TimestepEmbedder(hidden_dim,
                                        frequency_embedding_size=hidden_dim,
                                        max_period=1)

        self.joint_blocks = nn.ModuleList([
            JointBlock(hidden_dim,
                       num_heads,
                       mlp_ratio=mlp_ratio,
                       pre_only=(i == depth - fused_depth - 1)) for i in range(depth - fused_depth)
        ])

        self.fused_blocks = nn.ModuleList([
            MMDitSingleBlock(hidden_dim, num_heads, mlp_ratio=mlp_ratio, kernel_size=3, padding=1)
            for i in range(fused_depth)
        ])

        if latent_mean is None:
            # these values are not meant to be used
            # if you don't provide mean/std here, we should load them later from a checkpoint
            assert latent_std is None
            latent_mean = torch.ones(latent_dim).view(1, 1, -1).fill_(float('nan'))
            latent_std = torch.ones(latent_dim).view(1, 1, -1).fill_(float('nan'))
        else:
            assert latent_std is not None
            assert latent_mean.numel() == latent_dim, f'{latent_mean.numel()=} != {latent_dim=}'

        self.latent_mean = nn.Parameter(latent_mean.view(1, 1, -1), requires_grad=False)
        self.latent_std = nn.Parameter(latent_std.view(1, 1, -1), requires_grad=False)

        # Learnable null tokens for absent conditions / CFG
        self.empty_ref_seq_token = nn.Parameter(torch.zeros(1, ref_seq_dim), requires_grad=True)
        self.empty_ref_cond_feat = nn.Parameter(torch.zeros(1, ref_dim), requires_grad=True)
        self.empty_text_seq_token = nn.Parameter(torch.zeros(1, text_seq_dim), requires_grad=True)
        self.empty_text_cond_feat = nn.Parameter(torch.zeros(1, text_dim), requires_grad=True)
        self.empty_video_feat = nn.Parameter(torch.zeros(1, video_seq_dim), requires_grad=True)
        self.empty_video_cond_feat = nn.Parameter(torch.zeros(1, video_dim), requires_grad=True)
        self.empty_sync_feat = nn.Parameter(torch.zeros(1, sync_dim), requires_grad=True)

        self.initialize_weights()
        self.initialize_rotations()

    def initialize_rotations(self):
        base_freq = 1.0
        latent_rot = compute_rope_rotations(self._latent_seq_len,
                                            self.hidden_dim // self.num_heads,
                                            10000,
                                            freq_scaling=base_freq,
                                            device=self.device)
        video_rot = compute_rope_rotations(self._video_seq_len,
                                           self.hidden_dim // self.num_heads,
                                           10000,
                                           freq_scaling=base_freq * self._latent_seq_len /
                                           self._video_seq_len,
                                           device=self.device)

        self.latent_rot = nn.Buffer(latent_rot, persistent=False)
        self.video_rot = nn.Buffer(video_rot, persistent=False)

    def update_seq_lengths(self, latent_seq_len: int, video_seq_len: int,
                           sync_seq_len: int) -> None:
        self._latent_seq_len = latent_seq_len
        self._video_seq_len = video_seq_len
        self._sync_seq_len = sync_seq_len
        self.initialize_rotations()

    def initialize_weights(self):

        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.joint_blocks:
            nn.init.constant_(block.latent_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.latent_block.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(block.video_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.video_block.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(block.ref_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.ref_block.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(block.text_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.text_block.adaLN_modulation[-1].bias, 0)
        for block in self.fused_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.conv.weight, 0)
        nn.init.constant_(self.final_layer.conv.bias, 0)

        nn.init.constant_(self.sync_pos_emb, 0)
        nn.init.constant_(self.empty_video_feat, 0)
        nn.init.constant_(self.empty_video_cond_feat, 0)
        nn.init.constant_(self.empty_sync_feat, 0)
        nn.init.constant_(self.empty_ref_seq_token, 0)
        nn.init.constant_(self.empty_ref_cond_feat, 0)
        nn.init.constant_(self.empty_text_seq_token, 0)
        nn.init.constant_(self.empty_text_cond_feat, 0)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x.sub_(self.latent_mean).div_(self.latent_std)

    def unnormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x.mul_(self.latent_std).add_(self.latent_mean)

    def preprocess_conditions(self, video_f: torch.Tensor, sync_f: torch.Tensor,
                              ref_f: torch.Tensor,
                              video_f_c: torch.Tensor,
                              ref_f_c: torch.Tensor,
                              text_f: torch.Tensor,
                              text_f_c: torch.Tensor,
                              ref_key_padding_mask: Optional[torch.Tensor] = None,
                              text_key_padding_mask: Optional[torch.Tensor] = None,
                              gt_f_c: Optional[torch.Tensor] = None
                              ) -> PreprocessedConditions:
        """
        video_f: PE-AV video sequence features (B, video_seq_len, 1024)
        ref_f: PE-AV ref audio sequence features (B, T, 1792)
        video_f_c: PE-AV video global feature (B, 1024)
        ref_f_c: PE-AV ref audio global feature (B, 1024)
        text_f: PE-AV text sequence features (B, T, 1024)
        text_f_c: PE-AV text global feature (B, 1024)
        ref_key_padding_mask: (B, T) bool, True = padding
        text_key_padding_mask: (B, text_seq_len) bool, True = padding
        """
        assert video_f.shape[1] == self._video_seq_len, \
            f'{video_f.shape=} {self._video_seq_len=}'
        assert sync_f.shape[1] == self._sync_seq_len, \
            f'{sync_f.shape=} {self._sync_seq_len=}'

        bs = video_f.shape[0]

        if gt_f_c is not None:
            gt_f_c = gt_f_c.detach()

        # B * num_segments (24) * 8 * 768
        num_sync_segments = self._sync_seq_len // 8
        sync_f = sync_f.view(bs, num_sync_segments, 8, -1) + self.sync_pos_emb
        sync_f = sync_f.flatten(1, 2)  # (B, VN, D)

        video_f = self.video_input_proj(video_f)  # (B, video_seq_len, D)
        sync_f = self.sync_input_proj(sync_f)     # (B, sync_seq_len, D)
        ref_f = self.ref_seq_encoder(ref_f, ref_key_padding_mask)      # (B, ref_seq_len, D)
        text_f = self.text_seq_encoder(text_f, text_key_padding_mask)  # (B, text_seq_len, D)

        # upsample the sync features to match the audio
        sync_f = sync_f.transpose(1, 2)  # (B, D, VN)
        sync_f = F.interpolate(sync_f, size=self._latent_seq_len, mode='nearest-exact')
        sync_f = sync_f.transpose(1, 2)  # (B, N, D)

        video_f_c = self.video_cond_proj(video_f_c)  # (B, D)
        ref_f_c = self.ref_cond_proj(ref_f_c)        # (B, D)
        text_f_c = self.text_cond_proj(text_f_c)     # (B, D)

        return PreprocessedConditions(video_f=video_f,
                                      sync_f=sync_f,
                                      ref_f=ref_f,
                                      video_f_c=video_f_c,
                                      ref_f_c=ref_f_c,
                                      text_f=text_f,
                                      text_f_c=text_f_c,
                                      gt_f_c=gt_f_c)

    def predict_flow(self, latent: torch.Tensor, t: torch.Tensor,
                     conditions: PreprocessedConditions,
                     return_repa: bool = False):
        """for non-cacheable computations"""
        assert latent.shape[1] == self._latent_seq_len, f'{latent.shape=} {self._latent_seq_len=}'

        video_f = conditions.video_f
        sync_f = conditions.sync_f
        ref_f = conditions.ref_f
        video_f_c = conditions.video_f_c
        ref_f_c = conditions.ref_f_c
        text_f = conditions.text_f
        text_f_c = conditions.text_f_c

        latent = self.audio_input_proj(latent)  # (B, N, D)
        cond_global = self.global_cond_mlp(video_f_c + ref_f_c + text_f_c).unsqueeze(1)  # (B, 1, D)

        global_c = self.t_embed(t).unsqueeze(1) + cond_global  # (B, 1, D)
        extended_c = global_c + sync_f  # (B, T, D)

        repa_c = conditions.gt_f_c

        for block in self.joint_blocks:
            # 4-stream joint attention: latent + video + ref_audio + text
            latent, video_f, ref_f, text_f = block(latent, video_f, ref_f, text_f,
                                                   global_c, extended_c,
                                                   self.latent_rot, self.video_rot)

        repa_latent = None
        for idx, block in enumerate(self.fused_blocks):
            latent = block(latent, extended_c, self.latent_rot)
            if return_repa and idx + 1 == self.repa_depth:
                repa_latent = latent  # (B, latent_seq_len, D)

        flow = self.final_layer(latent, extended_c)  # (B, N, out_dim), remove t
        if return_repa:
            return flow, repa_latent, repa_c
        return flow

    def forward(self, latent: torch.Tensor, video_f: torch.Tensor, sync_f: torch.Tensor,
                ref_f: torch.Tensor, video_f_c: torch.Tensor, ref_f_c: torch.Tensor,
                text_f: torch.Tensor, text_f_c: torch.Tensor,
                t: torch.Tensor, ref_key_padding_mask: Optional[torch.Tensor] = None,
                text_key_padding_mask: Optional[torch.Tensor] = None,
                gt_f_c: Optional[torch.Tensor] = None,
                return_repa: bool = False):
        conditions = self.preprocess_conditions(video_f, sync_f, ref_f, video_f_c, ref_f_c,
                                                text_f, text_f_c, ref_key_padding_mask,
                                                text_key_padding_mask, gt_f_c)
        return self.predict_flow(latent, t, conditions, return_repa=return_repa)

    def get_empty_ref_sequence(self, bs: int) -> torch.Tensor:
        """null ref audio sequence: (bs, ref_seq_in_len_max, ref_seq_dim)"""
        return self.empty_ref_seq_token.view(1, 1, -1).expand(bs, self._ref_seq_in_len_max, -1)

    def get_empty_text_sequence(self, bs: int) -> torch.Tensor:
        """null text sequence: (bs, text_seq_len, text_seq_dim)"""
        return self.empty_text_seq_token.view(1, 1, -1).expand(bs, self._text_seq_len, -1)

    def get_empty_video_sequence(self, bs: int) -> torch.Tensor:
        return self.empty_video_feat.unsqueeze(0).expand(bs, self._video_seq_len, -1)

    def get_empty_sync_sequence(self, bs: int) -> torch.Tensor:
        return self.empty_sync_feat.unsqueeze(0).expand(bs, self._sync_seq_len, -1)

    def get_empty_conditions(self, bs: int) -> PreprocessedConditions:
        """All conditions filled with learnable null tokens (for CFG)."""
        empty_video = self.get_empty_video_sequence(1)
        empty_sync = self.get_empty_sync_sequence(1)
        empty_ref = self.get_empty_ref_sequence(1)   # (1, ref_seq_in_len_max, ref_seq_dim)
        empty_ref_c = self.empty_ref_cond_feat       # (1, ref_dim)
        empty_video_c = self.empty_video_cond_feat   # (1, video_dim)
        empty_text = self.get_empty_text_sequence(1) # (1, text_seq_len, text_seq_dim)
        empty_text_c = self.empty_text_cond_feat     # (1, text_dim)

        # null refs pass through the encoder without a mask (all tokens are null tokens)
        conditions = self.preprocess_conditions(empty_video, empty_sync, empty_ref,
                                                empty_video_c, empty_ref_c,
                                                empty_text, empty_text_c,
                                                ref_key_padding_mask=None)
        conditions.video_f = conditions.video_f.expand(bs, -1, -1)
        conditions.sync_f = conditions.sync_f.expand(bs, -1, -1)
        conditions.ref_f = conditions.ref_f.expand(bs, -1, -1)
        conditions.video_f_c = conditions.video_f_c.expand(bs, -1)
        conditions.ref_f_c = conditions.ref_f_c.expand(bs, -1)
        conditions.text_f = conditions.text_f.expand(bs, -1, -1)
        conditions.text_f_c = conditions.text_f_c.expand(bs, -1)

        return conditions

    def ode_wrapper(self, t: torch.Tensor, latent: torch.Tensor, conditions: PreprocessedConditions,
                    empty_conditions: PreprocessedConditions, cfg_strength: float) -> torch.Tensor:
        t = t * torch.ones(len(latent), device=latent.device, dtype=latent.dtype)

        if cfg_strength < 1.0:
            return self.predict_flow(latent, t, conditions)
        else:
            return (cfg_strength * self.predict_flow(latent, t, conditions) +
                    (1 - cfg_strength) * self.predict_flow(latent, t, empty_conditions))

    def load_weights(self, src_dict) -> None:
        if 't_embed.freqs' in src_dict:
            del src_dict['t_embed.freqs']
        if 'latent_rot' in src_dict:
            del src_dict['latent_rot']
        if 'video_rot' in src_dict:
            del src_dict['video_rot']

        self.load_state_dict(src_dict, strict=True)

    @property
    def device(self) -> torch.device:
        return self.latent_mean.device

    @property
    def latent_seq_len(self) -> int:
        return self._latent_seq_len

    @property
    def video_seq_len(self) -> int:
        return self._video_seq_len

    @property
    def sync_seq_len(self) -> int:
        return self._sync_seq_len

    @property
    def ref_seq_len(self) -> int:
        return self._ref_seq_len

    @property
    def text_seq_len(self) -> int:
        return self._text_seq_len


# ============================================================
# Model configurations
# video_seq_dim=1024 (PE-AV video pe_output), video_dim=1024 (PE-AV video global)
# ref_seq_dim=1792 (PE-AV audio last_hidden_state), ref_dim=1024 (PE-AV audio global)
# text_seq_dim=1024 (PE-AV text last_hidden_state), text_dim=1024 (PE-AV text global)
# ============================================================


def large_44k(**kwargs) -> ACMAudio:
    num_heads = 14
    return ACMAudio(latent_dim=40,
                    video_seq_dim=1024,
                    video_dim=1024,
                    sync_dim=768,
                    ref_dim=1024,
                    ref_seq_dim=1792,
                    hidden_dim=64 * num_heads,
                    depth=21,
                    fused_depth=14,
                    num_heads=num_heads,
                    latent_seq_len=345,
                    video_seq_len=80,
                    sync_seq_len=192,
                    **kwargs)


def get_my_acmaudio(name: str, **kwargs) -> ACMAudio:
    if name == 'large_44k':
        return large_44k(**kwargs)

    raise ValueError(f'Unknown model name: {name}')


if __name__ == '__main__':
    network = get_my_acmaudio('large_44k')

    # print the number of parameters in terms of millions
    num_params = sum(p.numel() for p in network.parameters()) / 1e6
    print(f'Number of parameters: {num_params:.2f}M')
