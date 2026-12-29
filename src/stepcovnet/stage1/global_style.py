"""Moonshot #14C: 2-Pass Whole-Song Global Style & Subdivision Conditioning.

Refines Pass-1 beat-level 48-slot draft logits using a mask-safe whole-song
summary (6 subdivision mean probabilities, 4 beat-density statistics, and
masked-mean beat representations) plus local-vs-song density contrast via a
zero-biased 2-layer dilated Conv1D (``dilation=1, 2``) and song-level FiLM
residual head.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.slot48 import placement_common as pc
from stepcovnet.stage1 import constants
from stepcovnet.stage1.models.baselines import transformer
from stepcovnet.stage1.models.families import common

_N_SUBDIV_GROUPS = 6
_N_DENSITY_STATS = 4
_LOCAL_EXTRA_DIMS = _N_SUBDIV_GROUPS + 2  # 6 subdiv probs + beat_density + contrast


def build_subdivision_index_groups(
    n_slots: int = constants.N_SLOTS,
) -> tuple[tuple[int, ...], ...]:
    """Return disjoint 48-slot subdivision index tuples ordered by resolution.

    Args:
        n_slots: Total slots per beat (must equal :data:`constants.N_SLOTS`).

    Returns:
        Six-tuple of sorted slot-index tuples for
        ``(quarter, 8th, 16th_off, 24th, 32nd, micro)``.

    Raises:
        ValueError: If ``n_slots`` does not equal :data:`constants.N_SLOTS`.
    """
    if int(n_slots) != constants.N_SLOTS:
        raise ValueError(f"n_slots must equal {constants.N_SLOTS}, got {n_slots}")
    set_quarter = {0}
    set_8th = {24}
    set_16th_off = {12, 36}
    set_24th = set(constants.INDICES_24TH) - set_quarter - set_8th - set_16th_off
    set_32nd = (
        set(constants.INDICES_32ND) - set_quarter - set_8th - set_16th_off - set_24th
    )
    set_micro = (
        set(range(constants.N_SLOTS))
        - set_quarter
        - set_8th
        - set_16th_off
        - set_24th
        - set_32nd
    )
    return (
        tuple(sorted(set_quarter)),
        tuple(sorted(set_8th)),
        tuple(sorted(set_16th_off)),
        tuple(sorted(set_24th)),
        tuple(sorted(set_32nd)),
        tuple(sorted(set_micro)),
    )


class GlobalSongStyleRefiner(nn.Module):
    """2-pass whole-song style and subdivision residual refiner over Pass-1 drafts.

    Computes a strictly masked song-level summary ``g_song`` over
    ``valid = beat_mask & audio_nonzero`` combining 6 rhythmic subdivision mean
    probabilities ``[quarter, 8th, 16th_off, 24th, 32nd, micro]``, 4 beat-density
    statistics ``[mean, std, rms, active_frac]``, and masked-mean ``h_beats``,
    alongside local-vs-song density contrast ``(beat_density - song_mean_density)``.
    Zero-biased projections, symmetric-padded dilated Conv1D layers
    (``dilation=1, 2``), song-conditioned FiLM modulation, and explicit ``valid``
    output masking guarantee exact ``0.0`` delta on silent/padded beats and
    exact tail-padding invariance.

    Attributes:
        d_model: Input beat-level hidden feature width.
        hidden_dim: Internal Conv1D / FiLM channel width.
        n_slots: Number of intra-beat slots (48).
        kernel_size: Symmetric Conv1D kernel size (3).
    """

    def __init__(
        self,
        d_model: int,
        *,
        hidden_dim: int | None = None,
        n_slots: int = constants.N_SLOTS,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if int(d_model) < 1:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if int(n_slots) != constants.N_SLOTS:
            raise ValueError(f"n_slots must equal {constants.N_SLOTS}, got {n_slots}")
        if int(kernel_size) < 1 or int(kernel_size) % 2 == 0:
            raise ValueError(
                f"kernel_size must be a positive odd integer, got {kernel_size}"
            )

        self.d_model = int(d_model)
        self.n_slots = int(n_slots)
        self.kernel_size = int(kernel_size)
        resolved_hidden = (
            min(128, max(16, self.d_model // 2))
            if hidden_dim is None
            else int(hidden_dim)
        )
        if resolved_hidden < 1:
            raise ValueError(f"hidden_dim must be positive, got {resolved_hidden}")
        self.hidden_dim = resolved_hidden

        idx_groups = build_subdivision_index_groups(self.n_slots)
        subdiv_mat = torch.zeros((self.n_slots, len(idx_groups)), dtype=torch.float32)
        for col, indices in enumerate(idx_groups):
            if indices:
                subdiv_mat[list(indices), col] = 1.0 / float(len(indices))
        self.register_buffer("_subdiv_weights", subdiv_mat, persistent=False)
        self._compiled_forward: Any = None

        local_in_dim = self.d_model + self.n_slots + _LOCAL_EXTRA_DIMS
        song_in_dim = _N_SUBDIV_GROUPS + _N_DENSITY_STATS + self.d_model
        pad_d1 = self.kernel_size // 2
        pad_d2 = self.kernel_size - 1  # dilation=2 * (kernel_size - 1) // 2

        self.in_proj = nn.Linear(local_in_dim, self.hidden_dim, bias=False)
        self.song_film = nn.Linear(song_in_dim, 2 * self.hidden_dim, bias=False)
        self.conv1 = nn.Conv1d(
            self.hidden_dim,
            self.hidden_dim,
            kernel_size=self.kernel_size,
            padding=pad_d1,
            dilation=1,
            bias=False,
        )
        self.conv2 = nn.Conv1d(
            self.hidden_dim,
            self.hidden_dim,
            kernel_size=self.kernel_size,
            padding=pad_d2,
            dilation=2,
            bias=False,
        )
        self.norm1 = transformer.ItgptRmsNorm(self.hidden_dim)
        self.norm2 = transformer.ItgptRmsNorm(self.hidden_dim)
        self.head_out = nn.Linear(self.hidden_dim, self.n_slots, bias=False)
        self.scale = nn.Parameter(torch.zeros(self.n_slots))

        for mod in (
            self.in_proj,
            self.song_film,
            self.conv1,
            self.conv2,
            self.head_out,
        ):
            pc.init_xavier_uniform(mod)

    def _compute_subdivision_probs(self, p_valid: torch.Tensor) -> torch.Tensor:
        """Compute per-beat mean probability across the 6 subdivision groups in one GEMM.

        Args:
            p_valid: Masked Pass-1 slot probabilities ``(B, T, 48)``.

        Returns:
            Float32 tensor of shape ``(B, T, 6)`` ordered as
            ``[quarter, 8th, 16th_off, 24th, 32nd, micro]``.
        """
        weights = cast(torch.Tensor, self._subdiv_weights).to(dtype=p_valid.dtype)
        return torch.matmul(p_valid, weights)

    def _forward_impl(
        self,
        h_beats: torch.Tensor,
        draft_logits: torch.Tensor,
        beat_mask: torch.Tensor,
        audio_nonzero: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compile-friendly inner forward path."""
        dev_type = (
            h_beats.device.type
            if h_beats.device.type in ("cuda", "cpu", "tpu", "xla")
            else "cpu"
        )
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            draft_fp32 = draft_logits.float()
            n_beats = int(draft_fp32.shape[1])
            if n_beats == 0:
                return draft_fp32, draft_fp32

            valid_bool = beat_mask.to(dtype=torch.bool) & audio_nonzero.to(
                dtype=torch.bool
            )
            valid_f = valid_bool.to(dtype=torch.float32)
            valid_3d = valid_f.unsqueeze(-1)
            valid_sum = valid_f.sum(dim=1, keepdim=True)
            has_valid = (valid_sum > 0.0).to(dtype=torch.float32)
            denom = valid_sum.clamp_min(1.0)

            h_fp32 = h_beats.float() * valid_3d
            p_valid = torch.sigmoid(draft_fp32) * valid_3d

            subdiv_beats = self._compute_subdivision_probs(p_valid) * valid_3d
            song_subdiv = subdiv_beats.sum(dim=1) / denom

            beat_density = p_valid.sum(dim=-1) * valid_f
            song_mean_density = beat_density.sum(dim=1, keepdim=True) / denom
            centered_density = (beat_density - song_mean_density) * valid_f
            song_var_density = (
                centered_density.square().sum(dim=1, keepdim=True) / denom
            )
            song_std_density = torch.sqrt(song_var_density + 1e-8) * has_valid
            song_rms_density = (
                torch.sqrt(
                    beat_density.square().sum(dim=1, keepdim=True) / denom + 1e-8
                )
                * has_valid
            )
            beat_active = (p_valid.amax(dim=-1) >= 0.5).to(
                dtype=torch.float32
            ) * valid_f
            song_active_frac = beat_active.sum(dim=1, keepdim=True) / denom

            h_song_mean = h_fp32.sum(dim=1) / denom
            g_song = torch.cat(
                [
                    song_subdiv,
                    song_mean_density,
                    song_std_density,
                    song_rms_density,
                    song_active_frac,
                    h_song_mean,
                ],
                dim=-1,
            )

            density_contrast = (beat_density - song_mean_density) * valid_f
            local_in = (
                torch.cat(
                    [
                        h_fp32,
                        p_valid,
                        subdiv_beats,
                        beat_density.unsqueeze(-1),
                        density_contrast.unsqueeze(-1),
                    ],
                    dim=-1,
                )
                * valid_3d
            )

            gamma, beta = self.song_film(g_song).unsqueeze(1).chunk(2, dim=-1)
            x = self.in_proj(local_in) * valid_3d
            x = (x * (1.0 + torch.tanh(gamma)) + beta) * valid_3d

            c1 = common.dilated_conv1d_last_channel(self.conv1, x) * valid_3d
            x = (x + nn_func.gelu(self.norm1(c1))) * valid_3d

            c2 = common.dilated_conv1d_last_channel(self.conv2, x) * valid_3d
            x = (x + nn_func.gelu(self.norm2(c2))) * valid_3d

            head_out = self.head_out(x) * valid_3d
            final_logits = draft_fp32 + self.scale * torch.tanh(head_out) * valid_3d
            return final_logits, draft_fp32

    def forward(
        self,
        h_beats: torch.Tensor,
        draft_logits: torch.Tensor,
        beat_mask: torch.Tensor,
        audio_nonzero: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refine Pass-1 draft logits using whole-song style conditioning.

        Args:
            h_beats: Beat-level encoder representations ``(B, T, d_model)``.
            draft_logits: Pass-1 48-slot logits ``(B, T, 48)``.
            beat_mask: Valid-beat mask ``(B, T)``.
            audio_nonzero: Non-silent beat mask ``(B, T)``.

        Returns:
            Tuple ``(final_logits, draft_logits)`` in float32, each of shape
            ``(B, T, 48)``.
        """
        if (
            self._compiled_forward is not None
            and not torch.compiler.is_compiling()
            and int(draft_logits.shape[1]) > 0
        ):
            common.mark_dynamic_dims(h_beats, (0, 1))
            common.mark_dynamic_dims(draft_logits, (0, 1))
            common.mark_dynamic_dims(beat_mask, (0, 1))
            common.mark_dynamic_dims(audio_nonzero, (0, 1))
            return self._compiled_forward(
                h_beats, draft_logits, beat_mask, audio_nonzero
            )
        return self._forward_impl(h_beats, draft_logits, beat_mask, audio_nonzero)
