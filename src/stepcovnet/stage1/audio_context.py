"""On-the-fly MERT/log-mel song-level self-similarity, motif, and flux context."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.stage1 import constants

SUBBEAT_CONTEXT_DIM = 4
BEAT_CONTEXT_DIM = 16
NOVELTY_LAGS = (1, 2, 4, 8, 16)
NOVELTY_CONTEXT_DIM = len(NOVELTY_LAGS) * 5
MOTIF_MIN_LAG_BEATS = 4
_NORM_EPS = 1e-6
_ZSCORE_CLIP = 4.0
_LAG_OFFSETS = (1, 4, 8, 16)
_FOOTE_WINDOWS = (4, 8)


def resolve_beat_mask_with_hint(
    inputs: dict[str, torch.Tensor],
    audio: torch.Tensor,
) -> tuple[torch.Tensor, bool]:
    """Resolve boolean valid-beat mask ``(B, T)`` and whether all beats are valid.

    Checks ``"beat_mask"``, then ``"mask"``, then ``"song_progress"`` (where
    padded beats are ``[0.0, 0.0]`` while real beats sum to ``1.0``), falling
    back to all-True with ``all_valid_hint=True`` when none are present.

    Args:
        inputs: Model input dictionary containing at least ``"audio"``.
        audio: Audio tensor of shape ``(B, T, ...)``.

    Returns:
        Tuple ``(beat_mask, all_valid_hint)`` where ``beat_mask`` is a boolean
        tensor ``(B, T)`` on ``audio.device`` and ``all_valid_hint`` is True
        when no mask key was supplied so all beats are guaranteed valid without
        a device-to-host sync.
    """
    batch_size = int(audio.shape[0])
    n_beats = int(audio.shape[1])
    if "beat_mask" in inputs:
        return (
            inputs["beat_mask"][:, :n_beats].to(device=audio.device, dtype=torch.bool),
            False,
        )
    if "mask" in inputs:
        return (
            inputs["mask"][:, :n_beats].to(device=audio.device, dtype=torch.bool),
            False,
        )
    if "song_progress" in inputs:
        sp = inputs["song_progress"][:, :n_beats].to(device=audio.device)
        return sp.abs().sum(dim=-1) > 0.5, False
    return (
        torch.ones((batch_size, n_beats), dtype=torch.bool, device=audio.device),
        True,
    )


def resolve_beat_mask(
    inputs: dict[str, torch.Tensor],
    audio: torch.Tensor,
) -> torch.Tensor:
    """Resolve the boolean valid-beat mask ``(B, T)`` from model inputs.

    Checks ``"beat_mask"``, then ``"mask"``, then ``"song_progress"`` (where
    padded beats are ``[0.0, 0.0]`` while real beats sum to ``1.0``), falling
    back to all-True when none are present.

    Args:
        inputs: Model input dictionary containing at least ``"audio"``.
        audio: Audio tensor of shape ``(B, T, ...)``.

    Returns:
        Boolean mask tensor of shape ``(B, T)`` on ``audio.device``.
    """
    mask, _ = resolve_beat_mask_with_hint(inputs, audio)
    return mask


def masked_song_progress(beat_mask: torch.Tensor) -> torch.Tensor:
    """Compute mask-safe normalized song progress ``[frac, 1 - frac]``.

    Normalizes beat indices by ``clamp(valid_beats - 1, min=1.0)`` rather than
    the padded length ``T`` so padded trailing beats do not shift progress
    features on real beats.

    Args:
        beat_mask: Valid-beat mask ``(B, T)``.

    Returns:
        Float32 tensor of shape ``(B, T, 2)`` zeroed on padded beats.
    """
    valid = beat_mask.to(dtype=torch.bool)
    batch_size, n_beats = valid.shape
    if n_beats == 0:
        return torch.zeros((batch_size, 0, 2), dtype=torch.float32, device=valid.device)
    valid_f = valid.float()
    denom = torch.clamp(valid_f.sum(dim=1, keepdim=True) - 1.0, min=1.0)
    idx = torch.arange(n_beats, dtype=torch.float32, device=valid.device).unsqueeze(0)
    frac = torch.clamp(idx / denom, 0.0, 1.0)
    progress = torch.stack([frac, 1.0 - frac], dim=-1)
    return progress * valid_f.unsqueeze(-1)


def neutral_song_progress(beat_mask: torch.Tensor) -> torch.Tensor:
    """Return neutral ``[0.5, 0.5]`` song progress on valid beats, ``[0, 0]`` on pad.

    Keeps ``abs().sum(-1) == 1.0 > 0.5`` on valid beats so downstream mask
    resolution via :func:`resolve_beat_mask_with_hint` remains exact while
    removing absolute beat-index position cues.

    Args:
        beat_mask: Valid-beat mask ``(B, T)``.

    Returns:
        Float32 tensor of shape ``(B, T, 2)`` equal to ``0.5`` on valid beats
        and ``0.0`` on padded beats.
    """
    valid_f = beat_mask.to(dtype=torch.bool).float().unsqueeze(-1)
    return (
        torch.full(
            (int(beat_mask.shape[0]), int(beat_mask.shape[1]), 2),
            0.5,
            dtype=torch.float32,
            device=beat_mask.device,
        )
        * valid_f
    )


def apply_song_progress_dropout(
    song_progress: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    prob: float = 0.0,
    training: bool = True,
    neutralize_all: bool = False,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Stochastically replace ``[frac, 1 - frac]`` with neutral ``[0.5, 0.5]``.

    Compile- and XLA/TPU-safe (no host syncs or Python loops). When
    ``prob == 0.0`` and ``neutralize_all`` is ``False``, returns
    ``song_progress`` unchanged for bit-exact backward compatibility.

    Args:
        song_progress: Song-progress tensor ``(B, T, 2)``.
        beat_mask: Valid-beat mask ``(B, T)``.
        prob: Per-sample probability in ``[0.0, 1.0]`` of neutralizing
            ``song_progress`` during training.
        training: Whether dropout is active (ignored when ``neutralize_all`` is
            ``True``).
        neutralize_all: If ``True``, deterministically replace all valid beats
            with ``[0.5, 0.5]`` regardless of ``training`` or ``prob``.
        generator: Optional CPU PyTorch RNG for deterministic sampling.

    Returns:
        Tensor of shape ``(B, T, 2)`` matching ``song_progress`` dtype/device.

    Raises:
        ValueError: If ``prob`` is non-finite or outside ``[0.0, 1.0]``.
    """
    prob_f = float(prob)
    if not math.isfinite(prob_f) or not (0.0 <= prob_f <= 1.0):
        raise ValueError(
            f"song_progress_dropout_prob must be in [0.0, 1.0], got {prob!r}"
        )
    if neutralize_all:
        return neutral_song_progress(beat_mask).to(
            dtype=song_progress.dtype, device=song_progress.device
        )
    if not training or prob_f <= 0.0:
        return song_progress
    batch_size = int(song_progress.shape[0])
    n_beats = int(song_progress.shape[1])
    if batch_size == 0 or n_beats == 0:
        return song_progress
    neutral = neutral_song_progress(beat_mask).to(
        dtype=song_progress.dtype, device=song_progress.device
    )
    if prob_f >= 1.0:
        return neutral
    if generator is not None:
        rand_vals = torch.rand(
            (batch_size, 1, 1), dtype=torch.float32, generator=generator
        ).to(device=song_progress.device)
    else:
        rand_vals = torch.rand(
            (batch_size, 1, 1), dtype=torch.float32, device=song_progress.device
        )
    drop_mask = rand_vals < prob_f
    return torch.where(drop_mask, neutral, song_progress)


def _masked_clipped_zscore(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute masked per-song z-score scaled into ``[-1, 1]``.

    Args:
        values: Float32 tensor of shape ``(B, L)``.
        mask: Boolean mask of shape ``(B, L)``.

    Returns:
        Float32 tensor of shape ``(B, L)`` zeroed where ``mask`` is False or
        per-song standard deviation is below ``1e-6``.
    """
    mask_f = mask.float()
    denom = torch.clamp(mask_f.sum(dim=1, keepdim=True), min=1.0)
    mean = (values * mask_f).sum(dim=1, keepdim=True) / denom
    centered = (values - mean) * mask_f
    var = (centered * centered).sum(dim=1, keepdim=True) / denom
    std = torch.sqrt(var)
    has_std = std > _NORM_EPS
    safe_std = torch.where(has_std, std, torch.ones_like(std))
    z = torch.where(has_std & mask, centered / safe_std, torch.zeros_like(values))
    return torch.clamp(z / _ZSCORE_CLIP, -1.0, 1.0)


def _causal_prev4_contrast(
    beat_energy: torch.Tensor, valid_b: torch.Tensor
) -> torch.Tensor:
    """Compute energy contrast vs the previous 4 valid beats normalized by song scale.

    Args:
        beat_energy: Per-beat energy tensor ``(B, T)``.
        valid_b: Boolean valid-beat mask ``(B, T)``.

    Returns:
        Float32 contrast tensor ``(B, T)`` bounded in ``[-1, 1]``.
    """
    batch_size, n_beats = beat_energy.shape
    valid_f = valid_b.float()
    padded_e = nn_func.pad(beat_energy * valid_f, (4, 0))
    padded_m = nn_func.pad(valid_f, (4, 0))
    prev_sum = torch.zeros(
        (batch_size, n_beats), dtype=torch.float32, device=beat_energy.device
    )
    prev_cnt = torch.zeros(
        (batch_size, n_beats), dtype=torch.float32, device=beat_energy.device
    )
    for offset in range(1, 5):
        start = 4 - offset
        end = start + n_beats
        prev_sum = prev_sum + padded_e[:, start:end]
        prev_cnt = prev_cnt + padded_m[:, start:end]
    has_prev = (prev_cnt > 0.5) & valid_b
    prev_mean = prev_sum / torch.clamp(prev_cnt, min=1.0)
    raw_diff = torch.where(
        has_prev, beat_energy - prev_mean, torch.zeros_like(beat_energy)
    )
    denom = torch.clamp(valid_f.sum(dim=1, keepdim=True), min=1.0)
    song_mean = (beat_energy * valid_f).sum(dim=1, keepdim=True) / denom
    song_var = (((beat_energy - song_mean) * valid_f) ** 2).sum(
        dim=1, keepdim=True
    ) / denom
    song_std = torch.sqrt(song_var)
    scale = torch.where(
        song_std > _NORM_EPS, song_std * _ZSCORE_CLIP, torch.ones_like(song_std)
    )
    out = torch.where(
        (song_std > _NORM_EPS) & has_prev,
        raw_diff / scale,
        torch.zeros_like(raw_diff),
    )
    return torch.clamp(out, -1.0, 1.0)


def _foote_novelty(
    unit: torch.Tensor,
    vec_valid: torch.Tensor,
    half_window: int,
) -> torch.Tensor:
    """Compute O(T*D) mask-safe Foote checkerboard novelty for half-width ``W``.

    Uses the exact rank-1 checkerboard identity over unit beat vectors:
    ``0.25 * ||mu_future - mu_past||^2`` in ``[0, 1]``, returning ``0.0``
    when either half-window contains no valid beats.

    Args:
        unit: Unit-normalized song-centered beat vectors ``(B, T, D)``.
        vec_valid: Boolean mask ``(B, T)`` of beats with non-zero centered norm.
        half_window: Window half-width ``W`` in beats (e.g. ``4`` or ``8``).

    Returns:
        Float32 novelty tensor of shape ``(B, T)`` in ``[0, 1]``.
    """
    batch_size, n_beats, _ = unit.shape
    w = int(half_window)
    valid_f = vec_valid.float()
    masked_u = unit * valid_f.unsqueeze(-1)

    # Prefix sums with leading zero allow O(T*D) exact sliding window averages.
    u_pad = nn_func.pad(masked_u, (0, 0, w, w))
    m_pad = nn_func.pad(valid_f, (w, w))
    cs_u = torch.cumsum(nn_func.pad(u_pad, (0, 0, 1, 0)), dim=1)  # (B, T + 2w + 1, D)
    cs_m = torch.cumsum(nn_func.pad(m_pad, (1, 0)), dim=1)  # (B, T + 2w + 1)

    # For beat t in [0, T), index in padded coords is p = t + w.
    # Past half: [p - w, p) -> cs[p] - cs[p - w]
    # Future half: [p, p + w) -> cs[p + w] - cs[p]
    sum_past = cs_u[:, w : w + n_beats, :] - cs_u[:, :n_beats, :]
    cnt_past = cs_m[:, w : w + n_beats] - cs_m[:, :n_beats]
    sum_fut = cs_u[:, 2 * w : 2 * w + n_beats, :] - cs_u[:, w : w + n_beats, :]
    cnt_fut = cs_m[:, 2 * w : 2 * w + n_beats] - cs_m[:, w : w + n_beats]

    mu_past = sum_past / torch.clamp(cnt_past.unsqueeze(-1), min=1.0)
    mu_fut = sum_fut / torch.clamp(cnt_fut.unsqueeze(-1), min=1.0)
    diff = mu_fut - mu_past
    nov = 0.25 * torch.sum(diff * diff, dim=-1)
    both_ok = vec_valid & (cnt_past > 0.5) & (cnt_fut > 0.5)
    return torch.where(both_ok, torch.clamp(nov, 0.0, 1.0), torch.zeros_like(nov))


def _normalize_audio_frames(audio: torch.Tensor) -> torch.Tensor:
    """Normalize MERT (4D/5D) or log-mel (5D) input into ``(B, T, 24, D)`` float32.

    Args:
        audio: Input audio tensor of shape ``(B, T, 24, D)``,
            ``(B, T, 24, L, D)``, or ``(B, T, 32, 80, 3)``.

    Returns:
        Float32 tensor of shape ``(B, T, 24, D_eff)``.

    Raises:
        ValueError: If ``audio`` does not have 4 or 5 dimensions.
    """
    if audio.ndim == 4:
        x = audio.float()
    else:
        if (
            int(audio.shape[2]) == constants.N_FRAMES_PER_BEAT
            and int(audio.shape[3]) == constants.N_MELS
            and int(audio.shape[4]) == constants.N_CHANNELS
        ):
            batch_size, n_beats = int(audio.shape[0]), int(audio.shape[1])
            flat = audio.float().reshape(
                batch_size * n_beats,
                constants.N_FRAMES_PER_BEAT,
                constants.N_MELS * constants.N_CHANNELS,
            )
            resampled = nn_func.interpolate(
                flat.transpose(1, 2),
                size=constants.CNN_FRAMES_OUT,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
            return resampled.reshape(
                batch_size,
                n_beats,
                constants.CNN_FRAMES_OUT,
                constants.N_MELS * constants.N_CHANNELS,
            )
        x = audio.float().mean(dim=-2)
    return x


def _extract_4d_frame_stats_fast(
    audio: torch.Tensor,
    valid_b: torch.Tensor,
    *,
    chunk_beats: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 4D sub-beat norms, adjacent cos/L2 flux, and beat mean without 4D fp32 copies.

    Uses ``vector_norm(..., dtype=float32)`` and batched ``matmul`` dot products
    plus algebraic identities ``||x_t - x_{t-1}||^2 = ||x_t||^2 + ||x_{t-1}||^2 - 2(x_t . x_{t-1})``
    so neither ``unit_c`` nor ``x[:, 1:] - x[:, :-1]`` nor full-song fp32 copies
    are materialized in HBM. On ``float16`` inputs, computes adjacent dot products
    in fp32 chunks to guarantee zero fp16 overflow even for large-magnitude tensors.
    """
    batch_size, n_beats, n_sub, feat_dim = (
        int(audio.shape[0]),
        int(audio.shape[1]),
        int(audio.shape[2]),
        int(audio.shape[3]),
    )
    n_total_sub = n_beats * n_sub
    vbf = valid_b.float()
    flat = audio.reshape(batch_size, n_total_sub, feat_dim)
    norm_1d = torch.linalg.vector_norm(flat, dim=-1, dtype=torch.float32)
    norm_2d = norm_1d.view(batch_size, n_beats, n_sub) * vbf.unsqueeze(-1)
    norm_1d_masked = norm_2d.reshape(batch_size, n_total_sub)
    norm_sq_1d = norm_1d_masked * norm_1d_masked
    beat_vec = audio.mean(dim=2, dtype=torch.float32) * vbf.unsqueeze(-1)

    if n_total_sub <= 1:
        empty = torch.zeros((batch_size, 0), dtype=torch.float32, device=audio.device)
        return norm_2d, empty, empty, beat_vec

    if audio.dtype == torch.float16 and not torch.compiler.is_compiling():
        chunk_sub = max(2, int(chunk_beats) * n_sub)
        dot_parts: list[torch.Tensor] = []
        prev_tail: torch.Tensor | None = None
        for start in range(0, n_total_sub, chunk_sub):
            end = min(n_total_sub, start + chunk_sub)
            xc = flat[:, start:end].float()
            if prev_tail is not None:
                dot_parts.append((prev_tail * xc[:, :1]).sum(dim=-1))
            if end - start > 1:
                dot_parts.append(
                    torch.matmul(xc[:, 1:].unsqueeze(-2), xc[:, :-1].unsqueeze(-1))
                    .squeeze(-1)
                    .squeeze(-1)
                )
            prev_tail = xc[:, -1:]
        dot_1d = torch.cat(dot_parts, dim=1)
    elif audio.dtype == torch.float16:
        dot_1d = (flat[:, 1:].float() * flat[:, :-1].float()).sum(dim=-1)
    else:
        dot_1d = (
            torch.matmul(flat[:, 1:].unsqueeze(-2), flat[:, :-1].unsqueeze(-1))
            .squeeze(-1)
            .squeeze(-1)
            .float()
        )

    vf = (
        valid_b.unsqueeze(-1)
        .expand(batch_size, n_beats, n_sub)
        .reshape(batch_size, n_total_sub)
    )
    pair_v = (
        vf[:, 1:]
        & vf[:, :-1]
        & (norm_1d_masked[:, 1:] > _NORM_EPS)
        & (norm_1d_masked[:, :-1] > _NORM_EPS)
    )
    denom = torch.clamp(
        norm_1d_masked[:, 1:] * norm_1d_masked[:, :-1], min=_NORM_EPS * _NORM_EPS
    )
    cos_adj = torch.clamp(dot_1d / denom, -1.0, 1.0)
    cos_dist = torch.where(pair_v, 0.5 * (1.0 - cos_adj), torch.zeros_like(cos_adj))
    l2_sq = (norm_sq_1d[:, 1:] + norm_sq_1d[:, :-1] - 2.0 * dot_1d).clamp(min=0.0)
    l2_raw_adj = torch.where(pair_v, torch.sqrt(l2_sq), torch.zeros_like(l2_sq))
    return norm_2d, cos_dist, l2_raw_adj, beat_vec


def _extract_subbeat_and_beat_vec_chunked(
    audio: torch.Tensor,
    valid_b: torch.Tensor,
    *,
    chunk_beats: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(frame_norm_2d, cos_dist, l2_raw_adj, beat_vec)`` in bounded VRAM.

    Processes slices along ``T`` in float32 so ``(B, T, 48, 5120)`` Dual-SSL
    inputs never materialize multi-GiB full-song float32 intermediates on CUDA.
    """
    batch_size = int(audio.shape[0])
    n_beats = int(audio.shape[1])
    n_sub = (
        constants.CNN_FRAMES_OUT
        if (
            audio.ndim == 5
            and int(audio.shape[2]) == constants.N_FRAMES_PER_BEAT
            and int(audio.shape[3]) == constants.N_MELS
            and int(audio.shape[4]) == constants.N_CHANNELS
        )
        else int(audio.shape[2])
    )
    n_total_sub = n_beats * n_sub
    valid_b_f = valid_b.float()

    frame_norm_chunks: list[torch.Tensor] = []
    cos_chunks: list[torch.Tensor] = []
    l2_chunks: list[torch.Tensor] = []
    beat_vec_chunks: list[torch.Tensor] = []

    prev_x_tail: torch.Tensor | None = None
    prev_unit_tail: torch.Tensor | None = None
    prev_norm_tail: torch.Tensor | None = None
    prev_v_tail: torch.Tensor | None = None

    for start in range(0, n_beats, chunk_beats):
        end = min(n_beats, start + chunk_beats)
        c_beats = end - start
        vb_c = valid_b[:, start:end]
        vbf_c = valid_b_f[:, start:end]
        x_c = _normalize_audio_frames(audio[:, start:end]) * vbf_c.view(
            batch_size, c_beats, 1, 1
        )
        beat_vec_chunks.append(x_c.mean(dim=2))

        feat_dim = int(x_c.shape[-1])
        x_c_flat = x_c.reshape(batch_size, c_beats * n_sub, feat_dim)
        del x_c
        norm_c = torch.linalg.vector_norm(x_c_flat, dim=-1, keepdim=True)
        unit_c = x_c_flat / torch.clamp(norm_c, min=_NORM_EPS)
        norm_c_1d = norm_c.squeeze(-1)
        frame_norm_chunks.append(norm_c_1d.view(batch_size, c_beats, n_sub))
        vf_c = (
            vb_c.unsqueeze(-1)
            .expand(batch_size, c_beats, n_sub)
            .reshape(batch_size, -1)
        )

        if prev_x_tail is not None:
            assert (
                prev_unit_tail is not None
                and prev_norm_tail is not None
                and prev_v_tail is not None
            )
            x_in = torch.cat([prev_x_tail, x_c_flat], dim=1)
            u_in = torch.cat([prev_unit_tail, unit_c], dim=1)
            n_in = torch.cat([prev_norm_tail, norm_c_1d], dim=1)
            v_in = torch.cat([prev_v_tail, vf_c], dim=1)
        else:
            x_in = x_c_flat
            u_in = unit_c
            n_in = norm_c_1d
            v_in = vf_c

        if int(x_in.shape[1]) > 1:
            pair_v = (
                v_in[:, 1:]
                & v_in[:, :-1]
                & (n_in[:, 1:] > _NORM_EPS)
                & (n_in[:, :-1] > _NORM_EPS)
            )
            cos_adj = torch.clamp((u_in[:, 1:] * u_in[:, :-1]).sum(dim=-1), -1.0, 1.0)
            cos_chunks.append(
                torch.where(pair_v, 0.5 * (1.0 - cos_adj), torch.zeros_like(cos_adj))
            )
            l2_adj = torch.linalg.vector_norm(x_in[:, 1:] - x_in[:, :-1], dim=-1)
            l2_chunks.append(torch.where(pair_v, l2_adj, torch.zeros_like(l2_adj)))

        prev_x_tail = x_c_flat[:, -1:].clone()
        prev_unit_tail = unit_c[:, -1:].clone()
        prev_norm_tail = norm_c_1d[:, -1:].clone()
        prev_v_tail = vf_c[:, -1:].clone()

    frame_norm_2d = torch.cat(frame_norm_chunks, dim=1)
    beat_vec = torch.cat(beat_vec_chunks, dim=1)
    if n_total_sub > 1:
        cos_dist = torch.cat(cos_chunks, dim=1)
        l2_raw_adj = torch.cat(l2_chunks, dim=1)
    else:
        cos_dist = torch.zeros(
            (batch_size, 0), dtype=torch.float32, device=audio.device
        )
        l2_raw_adj = torch.zeros(
            (batch_size, 0), dtype=torch.float32, device=audio.device
        )
    return frame_norm_2d, cos_dist, l2_raw_adj, beat_vec


def extract_audio_context(
    audio: torch.Tensor,
    beat_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract on-the-fly mask-safe song-level audio context features.

    Computes ``beat_ctx (B, T, 16)`` and ``subbeat_ctx (B, T, 24, 4)`` purely
    from ``inputs["audio"]`` without disk caches. Padded beats (where
    ``beat_mask`` is False) and zero-norm frames produce exact ``0.0`` with
    zero leakage into real beats.

    Channels in ``subbeat_ctx``:
        ``[flux_bwd_cos, flux_fwd_cos, flux_l2_z, sub_norm_contrast]``

    Channels in ``beat_ctx``:
        ``[norm_z, norm_rel_max, local_contrast_4b, crest_z, beat_flux_mean,
        beat_flux_max, flux_l2_z, sim_lag_1, sim_lag_4, sim_lag_8, sim_lag_16,
        causal_motif_max, future_motif_max, motif_mean_pos, foote_nov_w4,
        foote_nov_w8]``

    Args:
        audio: Beat-aligned MERT ``(B, T, 24, D)`` / ``(B, T, 24, L, D)`` or
            log-mel ``(B, T, 32, 80, 3)`` tensor.
        beat_mask: Optional valid-beat mask ``(B, T)``. When ``None``, all
            beats are treated as valid.

    Returns:
        Tuple ``(beat_ctx, subbeat_ctx)`` in ``float32`` with shapes
        ``(B, T, 16)`` and ``(B, T, 24, 4)``.
    """
    batch_size = int(audio.shape[0])
    n_beats = int(audio.shape[1])
    if audio.ndim == 4:
        n_sub = int(audio.shape[2])
    elif audio.ndim == 5:
        n_sub = (
            constants.CNN_FRAMES_OUT
            if (
                int(audio.shape[2]) == constants.N_FRAMES_PER_BEAT
                and int(audio.shape[3]) == constants.N_MELS
                and int(audio.shape[4]) == constants.N_CHANNELS
            )
            else int(audio.shape[2])
        )
    else:
        raise ValueError(
            f"Expected 4D or 5D audio tensor, got shape {tuple(audio.shape)}"
        )

    if beat_mask is None:
        valid_b = torch.ones(
            (batch_size, n_beats), dtype=torch.bool, device=audio.device
        )
    else:
        valid_b = beat_mask[:, :n_beats].to(device=audio.device, dtype=torch.bool)

    if n_beats == 0 or n_sub == 0:
        return (
            torch.zeros(
                (batch_size, n_beats, BEAT_CONTEXT_DIM),
                dtype=torch.float32,
                device=audio.device,
            ),
            torch.zeros(
                (batch_size, n_beats, n_sub, SUBBEAT_CONTEXT_DIM),
                dtype=torch.float32,
                device=audio.device,
            ),
        )

    valid_b_f = valid_b.float()
    n_total_sub = n_beats * n_sub
    valid_f = (
        valid_b.unsqueeze(-1)
        .expand(batch_size, n_beats, n_sub)
        .reshape(batch_size, n_total_sub)
    )
    use_4d_fast = audio.ndim == 4 and not runtime.is_tpu_device(audio.device)
    use_chunked = (
        audio.device.type == "cuda"
        and not torch.compiler.is_compiling()
        and not runtime.is_tpu_device(audio.device)
        and int(audio.numel()) > 4_000_000
    )
    if use_4d_fast:
        chunk_beats = max(16, min(128, 256 // max(1, batch_size)))
        frame_norm_2d, cos_dist, l2_raw_adj, beat_vec = _extract_4d_frame_stats_fast(
            audio, valid_b, chunk_beats=chunk_beats
        )
        flux_bwd_cos = nn_func.pad(cos_dist, (1, 0))
        flux_fwd_cos = nn_func.pad(cos_dist, (0, 1))
        flux_l2_raw = nn_func.pad(l2_raw_adj, (1, 0))
    elif use_chunked:
        chunk_beats = max(16, min(128, 256 // max(1, batch_size)))
        frame_norm_2d, cos_dist, l2_raw_adj, beat_vec = (
            _extract_subbeat_and_beat_vec_chunked(
                audio, valid_b, chunk_beats=chunk_beats
            )
        )
        flux_bwd_cos = nn_func.pad(cos_dist, (1, 0))
        flux_fwd_cos = nn_func.pad(cos_dist, (0, 1))
        flux_l2_raw = nn_func.pad(l2_raw_adj, (1, 0))
    else:
        x = _normalize_audio_frames(audio)
        feat_dim = int(x.shape[-1])
        x = x * valid_b_f.view(batch_size, n_beats, 1, 1)

        # 1. Sub-beat flux & norm contrast across flattened (B, T * n_sub, D).
        x_flat = x.reshape(batch_size, n_total_sub, feat_dim)
        x_norm = torch.linalg.vector_norm(x_flat, dim=-1, keepdim=True)
        x_unit = x_flat / torch.clamp(x_norm, min=_NORM_EPS)

        pair_valid = (
            valid_f[:, 1:]
            & valid_f[:, :-1]
            & (x_norm[:, 1:, 0] > _NORM_EPS)
            & (x_norm[:, :-1, 0] > _NORM_EPS)
        )
        cos_adj = torch.clamp((x_unit[:, 1:] * x_unit[:, :-1]).sum(dim=-1), -1.0, 1.0)
        cos_dist = torch.where(
            pair_valid, 0.5 * (1.0 - cos_adj), torch.zeros_like(cos_adj)
        )
        flux_bwd_cos = nn_func.pad(cos_dist, (1, 0))
        flux_fwd_cos = nn_func.pad(cos_dist, (0, 1))

        l2_adj = torch.linalg.vector_norm(x_flat[:, 1:] - x_flat[:, :-1], dim=-1)
        flux_l2_raw = nn_func.pad(
            torch.where(pair_valid, l2_adj, torch.zeros_like(l2_adj)), (1, 0)
        )
        frame_norm_2d = x_norm.squeeze(-1).view(batch_size, n_beats, n_sub)
        beat_vec = x.mean(dim=2)

    return _assemble_audio_context(
        frame_norm_2d=frame_norm_2d,
        flux_bwd_cos=flux_bwd_cos,
        flux_fwd_cos=flux_fwd_cos,
        flux_l2_raw=flux_l2_raw,
        beat_vec=beat_vec,
        valid_b=valid_b,
        valid_b_f=valid_b_f,
        valid_f=valid_f,
    )


def _assemble_audio_context(
    *,
    frame_norm_2d: torch.Tensor,
    flux_bwd_cos: torch.Tensor,
    flux_fwd_cos: torch.Tensor,
    flux_l2_raw: torch.Tensor,
    beat_vec: torch.Tensor,
    valid_b: torch.Tensor,
    valid_b_f: torch.Tensor,
    valid_f: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble ``(beat_ctx, subbeat_ctx)`` from precomputed frame/beat statistics."""
    batch_size, n_beats, n_sub = (
        int(frame_norm_2d.shape[0]),
        int(frame_norm_2d.shape[1]),
        int(frame_norm_2d.shape[2]),
    )
    device = frame_norm_2d.device
    flux_l2_z = _masked_clipped_zscore(flux_l2_raw, valid_f)

    beat_energy = frame_norm_2d.mean(dim=-1)
    beat_energy_exp = beat_energy.unsqueeze(-1)
    has_sub_energy = (
        valid_b.unsqueeze(-1)
        & (frame_norm_2d > _NORM_EPS)
        & (beat_energy_exp > _NORM_EPS)
    )
    sub_norm_contrast = torch.where(
        has_sub_energy,
        torch.clamp(
            (frame_norm_2d - beat_energy_exp)
            / torch.clamp(beat_energy_exp, min=_NORM_EPS),
            -1.0,
            1.0,
        ),
        torch.zeros_like(frame_norm_2d),
    )

    subbeat_ctx = torch.stack(
        [
            flux_bwd_cos.view(batch_size, n_beats, n_sub),
            flux_fwd_cos.view(batch_size, n_beats, n_sub),
            flux_l2_z.view(batch_size, n_beats, n_sub),
            sub_norm_contrast,
        ],
        dim=-1,
    ) * valid_b_f.view(batch_size, n_beats, 1, 1)

    beat_active = valid_b & (beat_energy > _NORM_EPS)
    norm_z = _masked_clipped_zscore(beat_energy, valid_b)
    song_max_e = (beat_energy * valid_b_f).amax(dim=1, keepdim=True)
    norm_rel_max = torch.where(
        beat_active & (song_max_e > _NORM_EPS),
        beat_energy / torch.clamp(song_max_e, min=_NORM_EPS),
        torch.zeros_like(beat_energy),
    )
    local_contrast_4b = _causal_prev4_contrast(beat_energy, valid_b)
    beat_peak = frame_norm_2d.amax(dim=-1)
    beat_crest = torch.where(
        beat_active,
        beat_peak / torch.clamp(beat_energy, min=_NORM_EPS),
        torch.zeros_like(beat_energy),
    )
    crest_z = _masked_clipped_zscore(beat_crest, beat_active)

    flux_bwd_2d = flux_bwd_cos.view(batch_size, n_beats, n_sub)
    beat_flux_mean = flux_bwd_2d.mean(dim=-1) * valid_b_f
    beat_flux_max = flux_bwd_2d.amax(dim=-1) * valid_b_f
    beat_l2_mean = flux_l2_raw.view(batch_size, n_beats, n_sub).mean(dim=-1)
    beat_flux_l2_z = _masked_clipped_zscore(beat_l2_mean, valid_b)

    n_valid = torch.clamp(valid_b_f.sum(dim=1, keepdim=True), min=1.0)
    song_mean = (beat_vec * valid_b_f.unsqueeze(-1)).sum(dim=1, keepdim=True) / (
        n_valid.unsqueeze(-1)
    )
    centered = (beat_vec - song_mean) * valid_b_f.unsqueeze(-1)
    c_norm = torch.linalg.vector_norm(centered, dim=-1, keepdim=True)
    vec_valid = valid_b & (c_norm.squeeze(-1) > _NORM_EPS)
    unit = (centered / torch.clamp(c_norm, min=_NORM_EPS)) * vec_valid.unsqueeze(
        -1
    ).float()

    lag_sims: list[torch.Tensor] = []
    for lag in _LAG_OFFSETS:
        if n_beats > lag:
            pair_ok_lag = vec_valid[:, lag:] & vec_valid[:, :-lag]
            sim_k = torch.clamp(
                torch.sum(unit[:, lag:] * unit[:, :-lag], dim=-1), -1.0, 1.0
            )
            sim_k = torch.where(pair_ok_lag, sim_k, torch.zeros_like(sim_k))
            lag_sims.append(nn_func.pad(sim_k, (lag, 0)))
        else:
            lag_sims.append(
                torch.zeros((batch_size, n_beats), dtype=torch.float32, device=device)
            )

    pair_ok = vec_valid.unsqueeze(2) & vec_valid.unsqueeze(1)
    ssm = torch.clamp(torch.bmm(unit, unit.transpose(1, 2)), -1.0, 1.0)
    ssm_pos = torch.where(pair_ok, torch.clamp(ssm, min=0.0), torch.zeros_like(ssm))

    tril_mask = torch.tril(
        torch.ones((n_beats, n_beats), dtype=torch.bool, device=device),
        diagonal=-MOTIF_MIN_LAG_BEATS,
    ).unsqueeze(0)
    triu_mask = torch.triu(
        torch.ones((n_beats, n_beats), dtype=torch.bool, device=device),
        diagonal=MOTIF_MIN_LAG_BEATS,
    ).unsqueeze(0)
    nonlocal_mask = (tril_mask | triu_mask) & pair_ok

    causal_motif_max = torch.where(
        tril_mask & pair_ok, ssm_pos, torch.zeros_like(ssm_pos)
    ).amax(dim=-1)
    future_motif_max = torch.where(
        triu_mask & pair_ok, ssm_pos, torch.zeros_like(ssm_pos)
    ).amax(dim=-1)
    nonlocal_cnt = torch.clamp(nonlocal_mask.float().sum(dim=-1), min=1.0)
    motif_mean_pos = (
        torch.where(nonlocal_mask, ssm_pos, torch.zeros_like(ssm_pos)).sum(dim=-1)
        / nonlocal_cnt
    )

    foote_w4 = _foote_novelty(unit, vec_valid, _FOOTE_WINDOWS[0])
    foote_w8 = _foote_novelty(unit, vec_valid, _FOOTE_WINDOWS[1])

    beat_ctx = torch.stack(
        [
            norm_z,
            norm_rel_max,
            local_contrast_4b,
            crest_z,
            beat_flux_mean,
            beat_flux_max,
            beat_flux_l2_z,
            *lag_sims,
            causal_motif_max,
            future_motif_max,
            motif_mean_pos,
            foote_w4,
            foote_w8,
        ],
        dim=-1,
    ) * valid_b_f.unsqueeze(-1)
    return beat_ctx, subbeat_ctx


def _compute_novelty_from_beat_stats(
    beat_feat: torch.Tensor,
    rms: torch.Tensor,
    active_f: torch.Tensor,
) -> torch.Tensor:
    """Compute 25-channel multi-lag novelty from pre-aggregated beat stats."""
    n_beats = int(beat_feat.shape[1])
    denom = active_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean_feat = (beat_feat * active_f.unsqueeze(-1)).sum(dim=1, keepdim=True) / (
        denom.unsqueeze(-1)
    )
    centered = (beat_feat - mean_feat) * active_f.unsqueeze(-1)
    feat_norm = (
        centered / centered.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    ) * active_f.unsqueeze(-1)
    rms_mean = (rms.sum(dim=1, keepdim=True) / denom).clamp(min=1e-6)

    channels: list[torch.Tensor] = []
    for lag in NOVELTY_LAGS:
        e_past = nn_func.pad(feat_norm, (0, 0, lag, 0))[:, :n_beats, :]
        r_past = nn_func.pad(rms, (lag, 0))[:, :n_beats]
        a_past = nn_func.pad(active_f, (lag, 0))[:, :n_beats]
        pair_past = active_f * a_past
        sim_past = (feat_norm * e_past).sum(dim=-1).clamp(-1.0, 1.0) * pair_past
        delta_past = ((rms - r_past) / rms_mean).clamp(-4.0, 4.0) * pair_past
        ratio_past = (
            torch.log((rms + 1e-6) / (r_past + 1e-6)).clamp(-4.0, 4.0) * pair_past
        )

        e_fut = nn_func.pad(feat_norm, (0, 0, 0, lag))[:, lag : lag + n_beats, :]
        r_fut = nn_func.pad(rms, (0, lag))[:, lag : lag + n_beats]
        a_fut = nn_func.pad(active_f, (0, lag))[:, lag : lag + n_beats]
        pair_fut = active_f * a_fut
        sim_fut = (feat_norm * e_fut).sum(dim=-1).clamp(-1.0, 1.0) * pair_fut
        delta_fut = ((r_fut - rms) / rms_mean).clamp(-4.0, 4.0) * pair_fut

        channels.extend([sim_past, sim_fut, delta_past, delta_fut, ratio_past])

    novelty = torch.stack(channels, dim=-1) * active_f.unsqueeze(-1)
    return novelty.to(dtype=torch.float32)


def extract_audio_context_and_novelty(
    audio: torch.Tensor,
    beat_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(beat_ctx, subbeat_ctx, novelty)`` in a single pass over 4D audio.

    Avoids scanning ``(B, T, 48, 3072)`` SSL tensors twice by reusing the exact
    per-frame L2 norms (for RMS energy & active-beat detection) and per-beat
    feature mean already produced for :func:`extract_audio_context`.
    """
    batch_size = int(audio.shape[0])
    n_beats = int(audio.shape[1])
    if beat_mask is None:
        valid_b = torch.ones(
            (batch_size, n_beats), dtype=torch.bool, device=audio.device
        )
    else:
        valid_b = beat_mask[:, :n_beats].to(device=audio.device, dtype=torch.bool)
    if audio.ndim != 4 or n_beats <= 0 or int(audio.shape[2]) <= 0:
        beat_ctx, subbeat_ctx = extract_audio_context(audio, valid_b)
        novelty = extract_acoustic_novelty(audio, valid_b)
        return beat_ctx, subbeat_ctx, novelty

    n_sub = int(audio.shape[2])
    feat_dim = int(audio.shape[3])
    valid_b_f = valid_b.float()
    n_total_sub = n_beats * n_sub
    valid_f = (
        valid_b.unsqueeze(-1)
        .expand(batch_size, n_beats, n_sub)
        .reshape(batch_size, n_total_sub)
    )
    if runtime.is_tpu_device(audio.device):
        beat_ctx, subbeat_ctx = extract_audio_context(audio, valid_b)
        novelty = extract_acoustic_novelty(audio, valid_b)
        return beat_ctx, subbeat_ctx, novelty

    chunk_beats = max(16, min(128, 256 // max(1, batch_size)))
    frame_norm_2d, cos_dist, l2_raw_adj, beat_vec = _extract_4d_frame_stats_fast(
        audio, valid_b, chunk_beats=chunk_beats
    )
    flux_bwd_cos = nn_func.pad(cos_dist, (1, 0))
    flux_fwd_cos = nn_func.pad(cos_dist, (0, 1))
    flux_l2_raw = nn_func.pad(l2_raw_adj, (1, 0))
    beat_ctx, subbeat_ctx = _assemble_audio_context(
        frame_norm_2d=frame_norm_2d,
        flux_bwd_cos=flux_bwd_cos,
        flux_fwd_cos=flux_fwd_cos,
        flux_l2_raw=flux_l2_raw,
        beat_vec=beat_vec,
        valid_b=valid_b,
        valid_b_f=valid_b_f,
        valid_f=valid_f,
    )

    # Reuse exact frame_norm_2d & beat_vec for acoustic novelty (zero extra audio pass!).
    norm_sq_2d = frame_norm_2d * frame_norm_2d
    active_f = (valid_b & (norm_sq_2d.amax(dim=-1) > 0.0)).to(dtype=torch.float32)
    rms = (
        torch.sqrt(norm_sq_2d.mean(dim=-1) / float(max(1, feat_dim)) + 1e-12) * active_f
    )
    novelty = _compute_novelty_from_beat_stats(beat_vec, rms, active_f)
    return beat_ctx, subbeat_ctx, novelty


def extract_acoustic_novelty(
    audio: torch.Tensor,
    beat_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute bidirectional multi-lag self-similarity & energy novelty features.

    For each lag ``k`` in ``{1, 2, 4, 8, 16}`` (representing ``±k`` beat
    offsets), computes mask-centered beat cosine similarity (past ``t-k`` and
    future ``t+k``), normalized energy deltas (past and future), and past
    log-energy ratio (``25`` channels total).

    Compile-safe, TPU/XLA-safe (no ``.item()`` or data-dependent branching),
    mask-safe against padded beats, and strictly ``0.0`` wherever
    ``audio == 0`` or ``~beat_mask``.

    Args:
        audio: Input audio tensor of shape ``(B, T, ...)``.
        beat_mask: Boolean valid-beat mask of shape ``(B, T)``.

    Returns:
        Float32 novelty tensor of shape ``(B, T, NOVELTY_CONTEXT_DIM)``.
    """
    batch_size = int(audio.shape[0])
    n_beats = int(audio.shape[1])
    if n_beats <= 0:
        return torch.zeros(
            (batch_size, 0, NOVELTY_CONTEXT_DIM),
            dtype=torch.float32,
            device=audio.device,
        )

    valid_b = beat_mask.to(dtype=torch.bool)
    if audio.ndim == 4 and not runtime.is_tpu_device(audio.device):
        feat_dim = int(audio.shape[3])
        norm_2d = torch.linalg.vector_norm(audio, dim=-1, dtype=torch.float32)
        active_f = (valid_b & (norm_2d.amax(dim=-1) > 0.0)).to(dtype=torch.float32)
        rms = (
            torch.sqrt(
                (norm_2d * norm_2d).mean(dim=-1) / float(max(1, feat_dim)) + 1e-12
            )
            * active_f
        )
        beat_feat = audio.mean(dim=2, dtype=torch.float32)
        return _compute_novelty_from_beat_stats(beat_feat, rms, active_f)

    reduce_dims = tuple(range(2, audio.ndim))
    if (
        audio.device.type == "cuda"
        and not torch.compiler.is_compiling()
        and not runtime.is_tpu_device(audio.device)
        and int(audio.numel()) > 4_000_000
    ):
        chunk_beats = max(16, min(128, 256 // max(1, batch_size)))
        nz_chunks: list[torch.Tensor] = []
        rms_chunks: list[torch.Tensor] = []
        bf_chunks: list[torch.Tensor] = []
        for start in range(0, n_beats, chunk_beats):
            end = min(n_beats, start + chunk_beats)
            xc = audio[:, start:end].float()
            nz_c = xc.abs().amax(dim=reduce_dims) > 0.0
            act_c = valid_b[:, start:end] & nz_c
            act_f_c = act_c.to(dtype=torch.float32)
            nz_chunks.append(act_f_c)
            rms_chunks.append(
                torch.sqrt(xc.pow(2).mean(dim=reduce_dims) + 1e-12) * act_f_c
            )
            bf_chunks.append(xc.mean(dim=2).reshape(batch_size, end - start, -1))
        active_f = torch.cat(nz_chunks, dim=1)
        rms = torch.cat(rms_chunks, dim=1)
        beat_feat = torch.cat(bf_chunks, dim=1)
    else:
        x = audio.float()
        audio_nz = x.abs().amax(dim=reduce_dims) > 0.0
        active = valid_b & audio_nz
        active_f = active.to(dtype=torch.float32)

        rms = torch.sqrt(x.pow(2).mean(dim=reduce_dims) + 1e-12) * active_f
        beat_feat = x.mean(dim=2).reshape(batch_size, n_beats, -1)

    return _compute_novelty_from_beat_stats(beat_feat, rms, active_f)
