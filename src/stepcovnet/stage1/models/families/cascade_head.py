"""Top-Down Hierarchical Subset Cascade head for Stage-1 onset placement (W2-A).

Conditions lower-difficulty placement on the same song's next-harder chart via
an explicit keep/drop + residual-add logit decomposition over shared Tier-1
audio features, using strictly pack-invariant scalar conditioning
``(child_density, parent_density, density_ratio, density_gap, bpm)`` with zero
raw ``meter`` or difficulty-tier inputs.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.slot48 import placement_common as pc
from stepcovnet.stage1 import constants, global_style
from stepcovnet.stage1.models.baselines import transformer
from stepcovnet.stage1.models.families import common

CASCADE_SCALAR_COND_DIM = 5
_N_SUBDIV_GROUPS = 6
_PARENT_SUMMARY_EXTRA_DIMS = _N_SUBDIV_GROUPS + 2  # 6 subdiv + beat_sum + beat_max
_LOCAL_EXTRA_DIMS = _N_SUBDIV_GROUPS + 3  # 6 subdiv + beat_dens + beat_max + contrast
_MIN_PARENT_DENSITY_DENOM = 0.05
_FP_NOISE_MIN_PROB = 0.35
_FP_NOISE_SPAN = 0.50
_SOFT_JITTER_MIN_PROB = 0.65
_SOFT_JITTER_SPAN = 0.34
_MUSICAL_NOISE_SLOTS: tuple[int, ...] = tuple(
    sorted(set(constants.INDICES_16TH) | set(constants.INDICES_24TH))
)
_MUSICAL_MASK_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_musical_noise_mask(device: torch.device) -> torch.Tensor:
    """Return cached ``(1, 1, 48)`` bool mask for 16th/24th FP-noise slots."""
    cached = _MUSICAL_MASK_CACHE.get(device)
    if cached is not None:
        return cached
    mask = torch.zeros((1, 1, constants.N_SLOTS), dtype=torch.bool, device=device)
    mask[0, 0, list(_MUSICAL_NOISE_SLOTS)] = True
    if not torch.compiler.is_compiling():
        _MUSICAL_MASK_CACHE[device] = mask
    return mask


def _encode_pack_invariant_scalars(
    child_density: torch.Tensor,
    parent_density: torch.Tensor,
    bpm: torch.Tensor,
) -> torch.Tensor:
    """Encode strictly pack-invariant ``(B, 5)`` cascade conditioning scalars.

    Features:
        0: normalized child target density ``clamp(d_c / 6, 0, 1)``
        1: normalized parent density ``clamp(d_p / 6, 0, 1)``
        2: normalized density retention ratio ``0.5 * clamp(d_c / max(d_p, 0.05), 0, 2)``
        3: normalized signed density gap ``clamp((d_p - d_c) / 6, -1, 1)``
        4: normalized BPM ``clamp((bpm - 40) / 360, 0, 1)``
    """
    d_c = child_density.float().reshape(-1, 1)
    d_p = parent_density.float().reshape(-1, 1)
    bpm_v = bpm.float().reshape(-1, 1)
    d_span = float(constants.MAX_DENSITY - constants.MIN_DENSITY)
    bpm_span = float(constants.MAX_BPM - constants.MIN_BPM)

    child_norm = torch.clamp((d_c - float(constants.MIN_DENSITY)) / d_span, 0.0, 1.0)
    parent_norm = torch.clamp((d_p - float(constants.MIN_DENSITY)) / d_span, 0.0, 1.0)
    ratio_norm = 0.5 * torch.clamp(
        d_c / d_p.clamp_min(_MIN_PARENT_DENSITY_DENOM), 0.0, 2.0
    )
    gap_norm = torch.clamp((d_p - d_c) / d_span, -1.0, 1.0)
    bpm_norm = torch.clamp((bpm_v - float(constants.MIN_BPM)) / bpm_span, 0.0, 1.0)
    return torch.cat(
        [child_norm, parent_norm, ratio_norm, gap_norm, bpm_norm],
        dim=-1,
    )


def _resolve_has_parent_gate(
    has_parent: torch.Tensor | None,
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Return ``(B, 1, 1)`` float32 per-sample parent availability gate in ``[0, 1]``."""
    if has_parent is None:
        return torch.ones((batch_size, 1, 1), dtype=torch.float32, device=device)
    return has_parent.float().reshape(batch_size, 1, 1).clamp(0.0, 1.0)


def _build_subdivision_weight_matrix(
    idx_groups: tuple[tuple[int, ...], ...],
    n_slots: int,
) -> torch.Tensor:
    """Build ``(n_slots, 6)`` float32 mean-pooling weight matrix for subdivision probs."""
    mat = torch.zeros((n_slots, len(idx_groups)), dtype=torch.float32)
    for col, indices in enumerate(idx_groups):
        if indices:
            mat[list(indices), col] = 1.0 / float(len(indices))
    return mat


def _compute_subdivision_probs(
    p_valid: torch.Tensor,
    subdiv_weights: torch.Tensor,
) -> torch.Tensor:
    """Compute per-beat mean probability across the 6 subdivision groups in one GEMM."""
    return torch.matmul(p_valid, subdiv_weights.to(dtype=p_valid.dtype))


class HierarchicalSubsetCascadeHead(nn.Module):
    """Top-down keep/drop + residual-add cascade head over shared audio features.

    Given base (independent-mode) logits ``ell_base`` and parent slot
    probabilities ``p_par`` in ``[0, 1]``:

    .. math::
        \\ell_{\\text{out}} = \\ell_{\\text{base}}
            + g \\cdot \\bigl(p_{\\text{par}} \\cdot \\Delta_{\\text{keep}}
            + (1 - p_{\\text{par}}) \\cdot \\Delta_{\\text{add}}\\bigr)

    where ``g = has_parent * (beat_mask & audio_nonzero)``. Zero-initialized
    output projections ensure step-0 identity parity and warm-start stability,
    while explicit ``g`` gating guarantees exact ``0.0`` delta on silent audio,
    padded beats, and independent-mode samples (``has_parent == 0`` or
    ``parent_probs is None``).

    Attributes:
        beat_width: Beat-level hidden feature width.
        hidden_dim: Internal Conv1D / FiLM channel width.
        n_slots: Number of intra-beat slots (48).
        kernel_size: Odd symmetric Conv1D kernel size along the beat axis.
    """

    def __init__(
        self,
        beat_width: int,
        *,
        hidden_dim: int | None = None,
        n_slots: int = constants.N_SLOTS,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if int(beat_width) < 1:
            raise ValueError(f"beat_width must be positive, got {beat_width}")
        if int(n_slots) != constants.N_SLOTS:
            raise ValueError(f"n_slots must equal {constants.N_SLOTS}, got {n_slots}")
        if int(kernel_size) < 1 or int(kernel_size) % 2 == 0:
            raise ValueError(
                f"kernel_size must be a positive odd integer, got {kernel_size}"
            )
        resolved_hidden = (
            min(192, max(32, int(beat_width) // 2))
            if hidden_dim is None
            else int(hidden_dim)
        )
        if resolved_hidden < 1:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")

        self.beat_width = int(beat_width)
        self.hidden_dim = resolved_hidden
        self.n_slots = int(n_slots)
        self.kernel_size = int(kernel_size)

        idx_groups = global_style.build_subdivision_index_groups(self.n_slots)
        self.register_buffer(
            "_subdiv_weights",
            _build_subdivision_weight_matrix(idx_groups, self.n_slots),
            persistent=False,
        )
        self._compiled_forward: Any = None

        beat_cond_in_dim = (
            self.n_slots + _PARENT_SUMMARY_EXTRA_DIMS + CASCADE_SCALAR_COND_DIM
        )
        self.parent_beat_proj = nn.Linear(beat_cond_in_dim, self.beat_width, bias=False)
        nn.init.zeros_(self.parent_beat_proj.weight)

        local_in_dim = self.beat_width + 2 * self.n_slots + _LOCAL_EXTRA_DIMS
        self.in_proj = nn.Linear(local_in_dim, self.hidden_dim, bias=False)
        self.cond_mlp_in = nn.Linear(CASCADE_SCALAR_COND_DIM, self.hidden_dim)
        self.cond_mlp_out = nn.Linear(self.hidden_dim, 2 * self.hidden_dim)
        nn.init.zeros_(self.cond_mlp_out.weight)
        nn.init.zeros_(self.cond_mlp_out.bias)

        pad_d1 = self.kernel_size // 2
        pad_d2 = self.kernel_size - 1
        pad_d4 = 2 * (self.kernel_size - 1)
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
        self.conv4 = nn.Conv1d(
            self.hidden_dim,
            self.hidden_dim,
            kernel_size=self.kernel_size,
            padding=pad_d4,
            dilation=4,
            bias=False,
        )
        self.norm1 = transformer.ItgptRmsNorm(self.hidden_dim)
        self.norm2 = transformer.ItgptRmsNorm(self.hidden_dim)
        self.norm4 = transformer.ItgptRmsNorm(self.hidden_dim)

        self.keep_head = nn.Linear(self.hidden_dim, self.n_slots, bias=False)
        self.add_head = nn.Linear(self.hidden_dim, self.n_slots, bias=False)
        nn.init.zeros_(self.keep_head.weight)
        nn.init.zeros_(self.add_head.weight)

        for mod in (
            self.in_proj,
            self.cond_mlp_in,
            self.conv1,
            self.conv2,
            self.conv4,
        ):
            pc.init_xavier_uniform(mod)

    def _subdiv_weights_buf(self) -> torch.Tensor:
        return cast(torch.Tensor, self._subdiv_weights)

    def project_parent_beat(
        self,
        parent_probs: torch.Tensor,
        *,
        child_density: torch.Tensor,
        parent_density: torch.Tensor | None,
        bpm: torch.Tensor,
        beat_mask: torch.Tensor,
        audio_nonzero: torch.Tensor,
        has_parent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project parent slot probabilities + pack-invariant scalars to beat width.

        Strictly gated by ``beat_mask & audio_nonzero`` and ``has_parent`` so
        silent beats, padded beats, and independent-mode samples receive exact
        ``0.0`` residual injection.
        """
        batch_size = int(parent_probs.shape[0])
        n_beats = int(parent_probs.shape[1])
        valid_f = (
            beat_mask.to(dtype=torch.bool) & audio_nonzero.to(dtype=torch.bool)
        ).to(dtype=torch.float32)
        has_par_3d = _resolve_has_parent_gate(
            has_parent, batch_size=batch_size, device=parent_probs.device
        )
        gate_3d = valid_f.unsqueeze(-1) * has_par_3d
        p_par = parent_probs.float().clamp(0.0, 1.0) * gate_3d
        par_subdiv = (
            _compute_subdivision_probs(p_par, self._subdiv_weights_buf()) * gate_3d
        )
        par_sum = p_par.sum(dim=-1, keepdim=True) * gate_3d
        par_max = p_par.amax(dim=-1, keepdim=True) * gate_3d
        if parent_density is None:
            denom = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            par_dens_eff = p_par.sum(dim=(1, 2)).unsqueeze(-1) / denom
        else:
            par_dens_eff = parent_density.float().reshape(batch_size, 1)
        cond_5 = _encode_pack_invariant_scalars(child_density, par_dens_eff, bpm)
        cond_bcast = cond_5.unsqueeze(1).expand(batch_size, n_beats, -1) * gate_3d
        feat = torch.cat([p_par, par_subdiv, par_sum, par_max, cond_bcast], dim=-1)
        return self.parent_beat_proj(feat) * gate_3d

    def _forward_impl(
        self,
        base_logits: torch.Tensor,
        h_beats: torch.Tensor,
        parent_probs: torch.Tensor,
        child_density: torch.Tensor,
        parent_density: torch.Tensor | None,
        bpm: torch.Tensor,
        beat_mask: torch.Tensor,
        audio_nonzero: torch.Tensor,
        has_parent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compile-friendly inner forward path with guaranteed non-None ``parent_probs``."""
        dev_type = (
            h_beats.device.type
            if h_beats.device.type in ("cuda", "cpu", "tpu", "xla")
            else "cpu"
        )
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            base_fp32 = base_logits.float()
            batch_size, n_beats, _ = base_fp32.shape
            if n_beats == 0:
                zeros = torch.zeros_like(base_fp32)
                return base_fp32, zeros, zeros

            valid_f = (
                beat_mask.to(dtype=torch.bool) & audio_nonzero.to(dtype=torch.bool)
            ).to(dtype=torch.float32)
            has_par_3d = _resolve_has_parent_gate(
                has_parent, batch_size=batch_size, device=base_fp32.device
            )
            gate_3d = valid_f.unsqueeze(-1) * has_par_3d

            p_par = parent_probs.float().clamp(0.0, 1.0) * gate_3d
            p_base = torch.sigmoid(base_fp32) * gate_3d
            h_fp32 = h_beats.float() * gate_3d

            par_subdiv = (
                _compute_subdivision_probs(p_par, self._subdiv_weights_buf()) * gate_3d
            )
            par_beat_dens = p_par.sum(dim=-1) * valid_f
            par_beat_max = p_par.amax(dim=-1) * valid_f
            denom = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            emp_par_dens = par_beat_dens.sum(dim=1, keepdim=True) / denom
            par_dens_eff = (
                emp_par_dens
                if parent_density is None
                else parent_density.float().reshape(batch_size, 1)
            )
            par_contrast = (par_beat_dens - emp_par_dens) * valid_f

            cond_5 = _encode_pack_invariant_scalars(child_density, par_dens_eff, bpm)
            cond_h = nn_func.gelu(self.cond_mlp_in(cond_5))
            gamma, beta = self.cond_mlp_out(cond_h).unsqueeze(1).chunk(2, dim=-1)

            local_in = (
                torch.cat(
                    [
                        h_fp32,
                        p_par,
                        p_base,
                        par_subdiv,
                        par_beat_dens.unsqueeze(-1),
                        par_beat_max.unsqueeze(-1),
                        par_contrast.unsqueeze(-1),
                    ],
                    dim=-1,
                )
                * gate_3d
            )
            x = self.in_proj(local_in) * gate_3d
            x = (x * (1.0 + torch.tanh(gamma)) + beta) * gate_3d

            c1 = common.dilated_conv1d_last_channel(self.conv1, x) * gate_3d
            x = (x + nn_func.gelu(self.norm1(c1))) * gate_3d

            c2 = common.dilated_conv1d_last_channel(self.conv2, x) * gate_3d
            x = (x + nn_func.gelu(self.norm2(c2))) * gate_3d

            c4 = common.dilated_conv1d_last_channel(self.conv4, x) * gate_3d
            x = (x + nn_func.gelu(self.norm4(c4))) * gate_3d

            keep_delta = self.keep_head(x) * gate_3d
            add_delta = self.add_head(x) * gate_3d
            cascade_delta = p_par * keep_delta + (1.0 - p_par) * add_delta
            final_logits = base_fp32 + gate_3d * cascade_delta
            return final_logits, keep_delta, add_delta

    def forward(
        self,
        base_logits: torch.Tensor,
        h_beats: torch.Tensor,
        *,
        parent_probs: torch.Tensor | None,
        child_density: torch.Tensor,
        parent_density: torch.Tensor | None,
        bpm: torch.Tensor,
        beat_mask: torch.Tensor,
        audio_nonzero: torch.Tensor,
        has_parent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Apply keep/drop + residual-add logit refinement conditioned on parent.

        Args:
            base_logits: Independent-mode 48-slot logits ``(B, T, 48)``.
            h_beats: Beat-level encoder representations ``(B, T, beat_width)``.
            parent_probs: Optional parent slot probabilities/mask ``(B, T, 48)``.
                When ``None``, returns ``(base_logits.float(), None, None)``.
            child_density: Pack-invariant child target density ``(B, 1)``.
            parent_density: Optional pack-invariant parent density ``(B, 1)``
                (inferred from ``parent_probs`` over valid beats when ``None``).
            bpm: Song tempo in BPM ``(B, 1)``.
            beat_mask: Valid-beat mask ``(B, T)``.
            audio_nonzero: Non-silent beat mask ``(B, T)``.
            has_parent: Optional per-sample parent availability mask ``(B, 1)``
                in ``{0, 1}`` enabling mixed independent + cascade batches.

        Returns:
            Tuple ``(final_logits, keep_delta, add_delta)`` in float32.
        """
        if parent_probs is None:
            return base_logits.float(), None, None
        if (
            self._compiled_forward is not None
            and not torch.compiler.is_compiling()
            and int(base_logits.shape[1]) > 0
        ):
            common.mark_dynamic_dims(base_logits, (0, 1))
            common.mark_dynamic_dims(h_beats, (0, 1))
            common.mark_dynamic_dims(parent_probs, (0, 1))
            common.mark_dynamic_dims(beat_mask, (0, 1))
            common.mark_dynamic_dims(audio_nonzero, (0, 1))
            return self._compiled_forward(
                base_logits,
                h_beats,
                parent_probs,
                child_density,
                parent_density,
                bpm,
                beat_mask,
                audio_nonzero,
                has_parent,
            )
        return self._forward_impl(
            base_logits,
            h_beats,
            parent_probs,
            child_density,
            parent_density,
            bpm,
            beat_mask,
            audio_nonzero,
            has_parent,
        )


def _rand_uniform_like(
    ref: torch.Tensor,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Sample ``Uniform[0, 1)`` matching ``ref`` safely under ``dynamic=True`` compile."""
    if generator is None:
        return torch.rand_like(ref, dtype=torch.float32)
    return torch.rand(
        ref.shape, dtype=torch.float32, device=ref.device, generator=generator
    )


def corrupt_parent_probs_for_training(
    parent_slots: torch.Tensor,
    has_parent: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    mask_dropout_prob: float = 0.15,
    none_prob: float = 0.25,
    fp_noise_prob: float = 0.01,
    soft_jitter_prob: float = 0.50,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply compile/XLA-safe exposure-bias noise and independent-mode dropout.

    Zero ``.item()`` calls and pure tensor ops so training traces cleanly under
    ``torch.compile(fullgraph=True)`` and TPU/XLA.

    Args:
        parent_slots: Teacher-forced parent binary slots ``(B, T, 48)``.
        has_parent: Per-sample parent availability ``(B, 1)`` in ``{0, 1}``.
        beat_mask: Valid-beat mask ``(B, T)``.
        mask_dropout_prob: Probability in ``[0, 1)`` of dropping each positive
            parent slot to ``0.0`` (simulating parent FNs).
        none_prob: Probability in ``[0, 1]`` of dropping a sample to independent
            mode (``has_parent = 0.0``).
        fp_noise_prob: Probability in ``[0, 1)`` of injecting a stray parent
            probability on negative musical 16th/24th slots (simulating parent FPs).
        soft_jitter_prob: Probability in ``[0, 1]`` of softening kept positive
            parent slots from ``1.0`` into ``Uniform[0.65, 0.99]`` to match
            continuous inference sigmoid probabilities.
        generator: Optional RNG generator for deterministic testing.

    Returns:
        Tuple ``(noisy_parent_probs, effective_has_parent)``.

    Raises:
        ValueError: If any probability argument is outside its valid range.
    """
    drop_p = float(mask_dropout_prob)
    none_p = float(none_prob)
    fp_p = float(fp_noise_prob)
    soft_p = float(soft_jitter_prob)
    if not (0.0 <= drop_p < 1.0):
        raise ValueError(
            f"mask_dropout_prob must be in [0.0, 1.0), got {mask_dropout_prob}"
        )
    if not (0.0 <= none_p <= 1.0):
        raise ValueError(f"none_prob must be in [0.0, 1.0], got {none_prob}")
    if not (0.0 <= fp_p < 1.0):
        raise ValueError(f"fp_noise_prob must be in [0.0, 1.0), got {fp_noise_prob}")
    if not (0.0 <= soft_p <= 1.0):
        raise ValueError(
            f"soft_jitter_prob must be in [0.0, 1.0], got {soft_jitter_prob}"
        )

    dev = parent_slots.device
    batch_size = int(parent_slots.shape[0])
    p_clean = parent_slots.float().clamp(0.0, 1.0)
    hp = has_parent.float().reshape(batch_size, 1).clamp(0.0, 1.0)
    valid_3d = (beat_mask > 0.5).to(dtype=torch.float32).unsqueeze(-1)

    if none_p > 0.0:
        keep_sample = (_rand_uniform_like(hp, generator) >= none_p).to(
            dtype=torch.float32
        )
        hp = hp * keep_sample

    is_pos = p_clean > 0.5
    p_noisy = p_clean
    if drop_p > 0.0:
        keep_pos = (_rand_uniform_like(p_clean, generator) >= drop_p).to(
            dtype=torch.float32
        )
        p_noisy = torch.where(is_pos, p_noisy * keep_pos, p_noisy)

    if soft_p > 0.0:
        kept_pos = p_noisy > 0.5
        do_soft = _rand_uniform_like(p_clean, generator) < soft_p
        soft_val = _SOFT_JITTER_MIN_PROB + _SOFT_JITTER_SPAN * _rand_uniform_like(
            p_clean, generator
        )
        p_noisy = torch.where(kept_pos & do_soft, soft_val, p_noisy)

    if fp_p > 0.0:
        musical_mask = _get_musical_noise_mask(dev)
        add_fp = (
            (~is_pos) & musical_mask & (_rand_uniform_like(p_clean, generator) < fp_p)
        )
        fp_val = _FP_NOISE_MIN_PROB + _FP_NOISE_SPAN * _rand_uniform_like(
            p_clean, generator
        )
        p_noisy = torch.where(add_fp, fp_val, p_noisy)

    gate_3d = valid_3d * hp.unsqueeze(-1)
    return (p_noisy * gate_3d).to(dtype=parent_slots.dtype), hp


__all__ = [
    "CASCADE_SCALAR_COND_DIM",
    "HierarchicalSubsetCascadeHead",
    "corrupt_parent_probs_for_training",
]
