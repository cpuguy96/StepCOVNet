from __future__ import annotations

from unittest import mock

import numpy as np
import torch
from torch import nn

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import eval_cli as e2e_eval_cli
from stepcovnet.e2e_eval import superbatch, types
from stepcovnet.e2e_eval.sweeps import superbatch_sweep
from stepcovnet.generator import arrow_models, pack_decode_solo, selection_audio
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import constants, models
from stepcovnet.stage2 import datasets as selection_datasets
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2.evaluation import (
    ensemble_generate,
    ensemble_generate_single,
    hold_lookahead_biomech,
)


def _tiny_exp() -> selection_config.SelectionExperimentConfig:
    return selection_config.SelectionExperimentConfig(
        dataset=selection_config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_difficulty_input=True,
            use_density_input=True,
        ),
        model=selection_config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            lstm_units=8,
            lstm_layers=1,
            d_model=16,
            n_heads=2,
            n_layers=1,
        ),
        run=selection_config.SelectionRunConfig(),
    )


class _DeterministicLookaheadModel(nn.Module):
    """Minimal fast-step model whose cache supports batched & single lookahead."""

    supports_freerun_cache = True

    def __init__(self, n_steps: int, seed: int = 7) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        table = np.full((n_steps, constants.N_ARROW_CLASSES), -6.0, dtype=np.float32)
        cands = [1, 2, 4, 8, 16, 32, 64, 128, 3, 5, 6, 9, 10, 12, 17, 18, 20, 33, 65]
        for t in range(n_steps):
            for c in cands:
                table[t, c] = float(rng.uniform(-1.5, 1.5))
            if t % 3 == 0:
                table[t, 1] = 2.0
                table[t, 5] = 1.85  # L+D jump
                table[t, 2] = 1.75  # L hold start
            elif t % 3 == 1:
                table[t, 4] = 2.0
                table[t, 3] = 1.8  # L release
                table[t, 64] = 1.9  # R tap
        self.register_buffer("table", torch.from_numpy(table))
        self.register_buffer(
            "step_weight", torch.linspace(0.0, 0.25, constants.N_ARROW_CLASSES)
        )
        self.dummy = nn.Parameter(torch.zeros(1))

    def init_freerun_cache(
        self,
        aux: object,
        *,
        audio_ctx: torch.Tensor | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        audio_valid_mask: torch.Tensor | None = None,
        max_cache_len: int | None = None,
        max_steps: int | None = None,
        static_cache: bool = False,
        dtype: torch.dtype | None = None,
    ) -> dict[str, object]:
        del audio_ctx, biaudio_ctx, valid_mask, audio_valid_mask
        del max_cache_len, max_steps, dtype
        bsz = int(aux) if isinstance(aux, int) else int(aux.shape[0])  # type: ignore[union-attr]
        return {
            "audio_ctx": torch.zeros((bsz, 1, 2)),
            "static_cache": bool(static_cache),
        }

    def forward_step(
        self,
        prev_t: torch.Tensor,
        step_aux: torch.Tensor,
        cache: dict[str, object],
        *,
        step_idx: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
        del step_aux
        pos = min(int(step_idx), int(self.table.shape[0]) - 1)
        prev_bias = (
            (prev_t[:, -1].float().unsqueeze(-1) % 7.0) * 0.05 * self.step_weight
        )
        logits = self.table[pos].unsqueeze(0) + prev_bias
        return {"logits": logits.unsqueeze(1)}, cache


def _make_chart(
    n_steps: int, difficulty: str = "challenge", meter: int = 10
) -> selection_datasets.SelectionChart:
    times = np.arange(n_steps, dtype=np.float64) * 0.22
    beats = np.arange(n_steps, dtype=np.float64) * 0.5
    return selection_datasets.SelectionChart(
        song_key="pack/s",
        difficulty=difficulty,
        meter=meter,
        bpm=136.0,
        density=4.0,
        times_sec=times,
        beats=beats,
        arrow_codes=np.zeros((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, constants.N_PANELS), dtype=np.float32),
        audio_path="",
        panel_recency=np.ones((n_steps, constants.N_PANELS), dtype=np.float32),
    )


def test_e2e_cli_and_sweep_forward_phase1f_beam_config() -> None:
    parser = e2e_eval_cli.build_parser()
    defaults = parser.parse_args(["--training_index_paths", "dummy.json"])
    assert defaults.selection_hold_lookahead_beam_t_nk is None
    assert defaults.selection_hold_lookahead_trigger_kinds is False
    assert defaults.selection_hold_lookahead_diverse_kinds is False
    assert defaults.selection_hold_lookahead_biomech_w == 0.0
    assert defaults.selection_hold_lookahead_motif_alpha == 0.0

    enabled = parser.parse_args(
        [
            "--training_index_paths",
            "dummy.json",
            "--selection_hold_lookahead_beam_t_nk",
            "0.85",
            "--selection_hold_lookahead_trigger_kinds",
            "--selection_hold_lookahead_diverse_kinds",
            "--selection_hold_lookahead_biomech_w",
            "0.6",
            "--selection_hold_lookahead_motif_alpha",
            "0.3",
        ]
    )
    assert enabled.selection_hold_lookahead_beam_t_nk == 0.85
    assert enabled.selection_hold_lookahead_trigger_kinds is True
    assert enabled.selection_hold_lookahead_diverse_kinds is True
    assert enabled.selection_hold_lookahead_biomech_w == 0.6
    assert enabled.selection_hold_lookahead_motif_alpha == 0.3

    def_ovr = superbatch_sweep.cand_decoding_overrides(types.E2eDecodingConfig())
    assert def_ovr["beam_note_kind_temperature"] is None
    assert def_ovr["trigger_kinds"] is False
    assert def_ovr["diverse_kinds"] is False
    assert def_ovr["biomech_weight"] == 0.0
    assert def_ovr["beam_motif_alpha"] == 0.0

    en_ovr = superbatch_sweep.cand_decoding_overrides(
        types.E2eDecodingConfig(
            selection_hold_lookahead_beam_t_nk=0.85,
            selection_hold_lookahead_trigger_kinds=True,
            selection_hold_lookahead_diverse_kinds=True,
            selection_hold_lookahead_biomech_w=0.6,
            selection_hold_lookahead_motif_alpha=0.3,
        )
    )
    assert en_ovr["beam_note_kind_temperature"] == 0.85
    assert en_ovr["trigger_kinds"] is True
    assert en_ovr["diverse_kinds"] is True
    assert en_ovr["biomech_weight"] == 0.6
    assert en_ovr["beam_motif_alpha"] == 0.3


def test_superbatch_and_pack_decode_forward_beam_config() -> None:
    exp = _tiny_exp()
    wrap = arrow_models.SelectionArrowModelWrapper(
        model=_DeterministicLookaheadModel(4), experiment=exp
    )
    ens = arrow_models.SelectionEnsembleArrowModelWrapper(
        members=(wrap, wrap), weights=(0.5, 0.5), blend_mode="logits"
    )
    audio_key = selection_audio.selection_audio_cache_key(exp)
    preloaded = selection_audio.PreloadedSelectionAudio(
        sel_pair=None,
        sel_ens=ens,
        song_audio=None,
        song_audio_map={audio_key: None},
    )
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 2.5, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    chart = types.E2eChartGroundTruth(
        song_key="pack/s",
        normalized_id="s",
        difficulty="challenge",
        meter=10,
        gt_times_sec=np.array([0.5, 1.0], dtype=np.float64),
        gt_arrow_codes=np.array([1, 4], dtype=np.int64),
        n_gt_beats=5,
        target_density=0.5,
        gt_beats=np.array([1.0, 2.0], dtype=np.float64),
    )
    song = types.E2eSongGroup(
        song_key="pack/s",
        normalized_id="s",
        audio_path="s.ogg",
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )

    calls: list[dict[str, object]] = []

    def _fake_batched(
        _loaded_models: object,
        charts_per_chart: list[list[object]],
        _weights: object,
        **kwargs: object,
    ) -> list[np.ndarray]:
        calls.append(kwargs)
        return [np.array([1, 4], dtype=np.int64) for _ in charts_per_chart]

    cfg_default = types.E2eDecodingConfig(
        selection_hold_lookahead=2, selection_mbr_beam=4
    )
    cfg_enabled = types.E2eDecodingConfig(
        selection_hold_lookahead=2,
        selection_mbr_beam=4,
        selection_hold_lookahead_beam_t_nk=0.9,
        selection_hold_lookahead_trigger_kinds=True,
        selection_hold_lookahead_diverse_kinds=True,
        selection_hold_lookahead_biomech_w=0.5,
        selection_hold_lookahead_motif_alpha=0.2,
    )

    with mock.patch.object(
        selection_eval,
        "generate_charts_ensemble_autoregressive_batched",
        side_effect=_fake_batched,
        autospec=True,
    ):
        for cfg in (cfg_default, cfg_enabled):
            timings = {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
            records: dict[str, list[dict[str, object]]] = {"e2e": []}
            counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
                "e2e": {"pack/s": []}
            }
            superbatch.evaluate_superbatch_with_decoding(
                [(song, {"e2e": grid}, {"e2e": [np.array([0.5, 1.0])]})],
                modes=("e2e",),
                cfg=cfg,
                seed_list=(42,),
                preloaded_per_song=[preloaded],
                arrow_model=ens,
                max_batch_size=8,
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
            )

        timings_l = [
            {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
            for _ in range(2)
        ]
        records_l: list[dict[str, list[dict[str, object]]]] = [{"e2e": []}, {"e2e": []}]
        counts_l: list[dict[str, dict[str, list[tuple[int, float, int]]]]] = [
            {"e2e": {"pack/s": []}},
            {"e2e": {"pack/s": []}},
        ]
        superbatch.evaluate_sweep_superbatch(
            [(song, {"e2e": grid}, {"e2e": [np.array([0.5, 1.0])]})],
            modes=("e2e",),
            decoding_configs=(cfg_default, cfg_enabled),
            seeds_per_cand=((42,), (42,)),
            preloaded_per_song=[preloaded],
            arrow_model=ens,
            max_batch_size=8,
            timings_list=timings_l,
            records_list=records_l,  # type: ignore[arg-type]
            counts_list=counts_l,
        )

    assert len(calls) == 3
    assert calls[0]["beam_config"] is None
    assert calls[1]["beam_config"] == hold_lookahead_biomech.LookaheadBeamConfig(
        beam_note_kind_temperature=0.9,
        trigger_kinds=True,
        diverse_kinds=True,
        biomech_weight=0.5,
        beam_motif_alpha=0.2,
    )
    # Sweep carries per-row overrides for both default and enabled candidates.
    sweep_ovrs = calls[2]["per_chart_decoding"]
    assert isinstance(sweep_ovrs, list) and len(sweep_ovrs) == 2
    assert sweep_ovrs[0]["trigger_kinds"] is False
    assert sweep_ovrs[1]["trigger_kinds"] is True
    assert sweep_ovrs[1]["biomech_weight"] == 0.5
    assert sweep_ovrs[1]["beam_motif_alpha"] == 0.2

    solo_calls: list[dict[str, object]] = []
    with mock.patch.object(
        pack_decode_solo.selection_decode,
        "predict_selection_ensemble_arrow_codes_for_onsets",
        side_effect=lambda *_a, **kw: (
            solo_calls.append(kw) or (np.array([0.5, 1.0]), np.array([1, 4]))
        ),
        autospec=True,
    ):
        pack_decode_solo.decode_arrows_for_onsets(
            np.array([0.5, 1.0]),
            arrow_model=ens,
            audio_path="s.ogg",
            bpm=120,
            beat_grid=grid,
            difficulty="challenge",
            meter=10,
            target_density=0.5,
            preloaded_audio=preloaded,
            selection_hold_lookahead=2,
            selection_mbr_beam=4,
            selection_hold_lookahead_beam_t_nk=0.9,
            selection_hold_lookahead_trigger_kinds=True,
            selection_hold_lookahead_diverse_kinds=True,
            selection_hold_lookahead_biomech_w=0.5,
            selection_hold_lookahead_motif_alpha=0.2,
            seed=42,
        )
    assert len(solo_calls) == 1
    assert solo_calls[0]["beam_note_kind_temperature"] == 0.9
    assert solo_calls[0]["trigger_kinds"] is True
    assert solo_calls[0]["diverse_kinds"] is True
    assert solo_calls[0]["biomech_weight"] == 0.5
    assert solo_calls[0]["beam_motif_alpha"] == 0.2


def test_single_vs_batched_parity_and_default_zero_diff() -> None:
    torch.manual_seed(11)
    exp = _tiny_exp()
    mdl = models.build_selection_model(exp).eval()
    ch_a = _make_chart(14, difficulty="challenge", meter=10)
    ch_b = _make_chart(12, difficulty="hard", meter=8)
    loaded = [(mdl, exp)]
    dev = torch.device("cpu")

    # 1. Zero-diff backward compatibility: beam_config=None == default LookaheadBeamConfig().
    base_b = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
        loaded,
        [[ch_a], [ch_b]],
        [1.0],
        blend_mode="logits",
        device=dev,
        greedy=True,
        hold_lookahead=2,
        mbr_beam=4,
        beam_config=None,
        compile_step=False,
    )
    def_b = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
        loaded,
        [[ch_a], [ch_b]],
        [1.0],
        blend_mode="logits",
        device=dev,
        greedy=True,
        hold_lookahead=2,
        mbr_beam=4,
        beam_config=hold_lookahead_biomech.LookaheadBeamConfig(),
        compile_step=False,
    )
    base_s_a = ensemble_generate_single.generate_chart_ensemble_autoregressive(
        loaded,
        [ch_a],
        [1.0],
        blend_mode="logits",
        device=dev,
        greedy=True,
        hold_lookahead=2,
        mbr_beam=4,
        beam_config=None,
        compile_step=False,
    )
    def_s_a = ensemble_generate_single.generate_chart_ensemble_autoregressive(
        loaded,
        [ch_a],
        [1.0],
        blend_mode="logits",
        device=dev,
        greedy=True,
        hold_lookahead=2,
        mbr_beam=4,
        beam_config=hold_lookahead_biomech.LookaheadBeamConfig(),
        compile_step=False,
    )
    np.testing.assert_array_equal(base_b[0], def_b[0])
    np.testing.assert_array_equal(base_b[1], def_b[1])
    np.testing.assert_array_equal(base_s_a, def_s_a)
    np.testing.assert_array_equal(base_b[0], base_s_a)

    # 2. Bit-exact single vs batched parity with Phase 1F beam_config enabled.
    beam_cfg = hold_lookahead_biomech.LookaheadBeamConfig(
        beam_note_kind_temperature=0.85,
        trigger_kinds=True,
        diverse_kinds=True,
        biomech_weight=0.75,
        beam_motif_alpha=0.0,
    )
    p1f_b = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
        loaded,
        [[ch_a], [ch_b]],
        [1.0],
        blend_mode="logits",
        device=dev,
        greedy=True,
        hold_lookahead=2,
        mbr_beam=4,
        beam_config=beam_cfg,
        compile_step=False,
    )
    p1f_s_a = ensemble_generate_single.generate_chart_ensemble_autoregressive(
        loaded,
        [ch_a],
        [1.0],
        blend_mode="logits",
        device=dev,
        greedy=True,
        hold_lookahead=2,
        mbr_beam=4,
        beam_config=beam_cfg,
        compile_step=False,
    )
    p1f_s_b = ensemble_generate_single.generate_chart_ensemble_autoregressive(
        loaded,
        [ch_b],
        [1.0],
        blend_mode="logits",
        device=dev,
        greedy=True,
        hold_lookahead=2,
        mbr_beam=4,
        beam_config=beam_cfg,
        compile_step=False,
    )
    np.testing.assert_array_equal(p1f_b[0], p1f_s_a)
    np.testing.assert_array_equal(p1f_b[1], p1f_s_b)


def test_solo_sweep_coalesces_into_single_batched_call_with_exact_parity() -> None:
    torch.manual_seed(17)
    exp = _tiny_exp()
    mdl = models.build_selection_model(exp).eval()
    onsets = np.linspace(0.5, 4.0, 10, dtype=np.float64)
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 6.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0, 2.0, 4.0], dtype=np.float64),
        bpm=120.0,
        tracker="beat_this",
    )
    loaded = selection_audio.PreloadedSelectionAudio(
        sel_pair=(mdl, exp),
        sel_ens=None,
        song_audio=None,
        song_audio_map=None,
    )
    ovrs = [
        {"s1_hold_prior_alpha": 1.0, "s1_hold_prior_center": 0.4},
        {"s1_hold_prior_alpha": 3.0, "s1_hold_prior_center": 0.4},
        {
            "s1_hold_prior_alpha": 3.0,
            "s1_hold_prior_center": 0.4,
            "s1_jump_prior_alpha": 2.0,
        },
        {
            "s1_hold_prior_alpha": 5.0,
            "s1_hold_prior_center": 0.4,
            "s1_jump_prior_alpha": 3.0,
        },
    ]
    hp = np.linspace(0.1, 0.9, 10, dtype=np.float32)
    jp = np.linspace(0.2, 0.8, 10, dtype=np.float32)
    base_kw = {
        "loaded": loaded,
        "bpm_per_idx": [120] * 4,
        "grid_per_idx": [grid] * 4,
        "seed_per_idx": [42] * 4,
        "eff_chunk_size": 16,
        "audio_path": "s.ogg",
        "audio_paths": None,
        "preloaded_audios": None,
        "selection_precision": "fp32",
        "compile_selection_step": False,
        "selection_greedy": True,
        "selection_temperature": 1.0,
        "selection_top_p": 0.95,
        "selection_kind_preserving_top_p": True,
        "selection_hold_bias": 0.0,
        "selection_rep_penalty": 1.07,
        "selection_crossover_penalty": 0.0,
        "selection_crossover_deadband": 0.0,
        "selection_doublestep_penalty": 3.0,
        "selection_hold_chain_penalty": 0.0,
        "selection_streak_penalty": 0.0,
        "selection_hold_dur_decode_weight": 0.0,
        "selection_s1_hold_prior_alpha": 0.0,
        "selection_s1_hold_prior_center": 0.5,
        "default_jump_guard": "preserve_jump_odds",
        "s1_hold_end_alpha": 0.0,
        "s1_hold_end_center": 0.5,
        "selection_s1_jump_prior_alpha": 0.0,
        "selection_s1_jump_prior_center": 0.5,
        "selection_s1_hold_rate_control": 0.0,
        "selection_s1_hold_rc_gate": 0.0,
        "selection_rate_control": False,
        "selection_note_kind_temperature": 1.0,
        "selection_weight_int8": False,
        "h_la": 0,
        "k_la": 4,
        "mode_la": "mbr",
        "margin_la": 0.0,
    }
    orig_fn = (
        pack_decode_solo.selection_eval.generate_charts_ensemble_autoregressive_batched
    )
    call_batch_sizes: list[int] = []

    def _spy(*a: object, **kw: object) -> object:
        call_batch_sizes.append(len(a[1]))  # type: ignore[arg-type]
        return orig_fn(*a, **kw)  # type: ignore[arg-type]

    with mock.patch.object(
        pack_decode_solo.selection_eval,
        "generate_charts_ensemble_autoregressive_batched",
        side_effect=_spy,
        autospec=True,
    ):
        coalesced = pack_decode_solo.decode_pack_solo_chunks(
            norm_specs=[(onsets, "hard", 8, 1.0)] * 4,
            non_empty_indices=[0, 1, 2, 3],
            resolved_bands=["v4"] * 4,
            resolved_per_chart=ovrs,
            cal_s1_holds=[hp] * 4,
            norm_s1_hold_ends=[None] * 4,
            norm_s1_slots=[None] * 4,
            norm_s1_jumps=[jp] * 4,
            results=[(np.zeros(0), np.zeros(0, dtype=np.int64))] * 4,
            **base_kw,  # type: ignore[arg-type]
        )
    # Must coalesce all 4 distinct override arms into ONE single batched call
    assert call_batch_sizes == [4]
    # Exact parity against decoding each arm individually
    for i, ovr in enumerate(ovrs):
        solo_kw = dict(base_kw)
        solo_kw["bpm_per_idx"] = [120]
        solo_kw["grid_per_idx"] = [grid]
        solo_kw["seed_per_idx"] = [42]
        single = pack_decode_solo.decode_pack_solo_chunks(
            norm_specs=[(onsets, "hard", 8, 1.0)],
            non_empty_indices=[0],
            resolved_bands=["v4"],
            resolved_per_chart=[ovr],
            cal_s1_holds=[hp],
            norm_s1_hold_ends=[None],
            norm_s1_slots=[None],
            norm_s1_jumps=[jp],
            results=[(np.zeros(0), np.zeros(0, dtype=np.int64))],
            **solo_kw,  # type: ignore[arg-type]
        )
        np.testing.assert_array_equal(coalesced[i][1], single[0][1])
