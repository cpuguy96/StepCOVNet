import argparse
import inspect
import json
import pathlib
import tempfile
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking, e2e_eval, generator
from stepcovnet.e2e_eval import eval_cli, eval_cli_helpers, joint_rerank_scorer
from stepcovnet.generator import arrow_models, preset_loading, selection_audio
from stepcovnet.generator import presets as generator_presets
from stepcovnet.stage1 import constants as stage1_constants
from stepcovnet.stage2 import config as s2_config
from stepcovnet.stage2 import constants as s2_constants
from stepcovnet.stage2 import models as s2_models


def _make_grid(n_beats: int = 10, bpm: float = 120.0) -> beat_tracking.BeatGrid:
    ibi = 60.0 / bpm
    beat_times = np.arange(n_beats, dtype=np.float64) * ibi
    downbeats = beat_times[::4]
    return beat_tracking.BeatGrid(
        beat_times=beat_times,
        downbeat_times=downbeats,
        bpm=bpm,
        tracker="oracle",
    )


def _make_tiny_selection_wrapper(
    *, seed: int = 0, use_audio: bool = False
) -> arrow_models.SelectionArrowModelWrapper:
    torch.manual_seed(seed)
    exp = s2_config.SelectionExperimentConfig(
        dataset=s2_config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=(
                s2_constants.AUDIO_TYPE_MERT
                if use_audio
                else s2_constants.AUDIO_TYPE_NONE
            ),
            context_len=16,
            use_beat_phase=True,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_foot_stance_input=False,
        ),
        model=s2_config.SelectionModelConfig(
            model_type=s2_constants.MODEL_TYPE_DDC,
            lstm_units=16,
            lstm_layers=1,
            dropout_rate=0.0,
        ),
        run=s2_config.SelectionRunConfig(),
    )
    mdl = s2_models.build_selection_model(exp)
    mdl.eval()
    return arrow_models.SelectionArrowModelWrapper(model=mdl, experiment=exp)


def test_defaults_and_cli_parsing_and_validation() -> None:
    cfg = e2e_eval.E2eDecodingConfig()
    assert cfg.joint_rerank_lambda == 0.0
    assert cfg.joint_rerank_top_m == 2
    assert cfg.joint_rerank_low == 0.35
    assert cfg.joint_rerank_high == 0.65
    assert cfg.joint_rerank_max_candidates == 8

    parser = eval_cli.build_parser()
    defaults = parser.parse_args(["--training_index_paths", "dummy.json"])
    assert defaults.joint_rerank_lambda == 0.0
    assert defaults.joint_rerank_top_m == 2
    assert defaults.joint_rerank_low == 0.35
    assert defaults.joint_rerank_high == 0.65
    assert defaults.joint_rerank_max_candidates == 8

    parsed = parser.parse_args(
        [
            "--training_index_paths",
            "dummy.json",
            "--joint-rerank-lambda",
            "0.35",
            "--joint-rerank-top-m",
            "3",
            "--joint-rerank-low",
            "0.30",
            "--joint-rerank-high",
            "0.70",
            "--joint-rerank-max-candidates",
            "4",
        ]
    )
    eval_cli_helpers.validate_cli_args(parser, parsed)
    assert parsed.joint_rerank_lambda == pytest.approx(0.35)
    assert parsed.joint_rerank_top_m == 3
    assert parsed.joint_rerank_low == pytest.approx(0.30)
    assert parsed.joint_rerank_high == pytest.approx(0.70)
    assert parsed.joint_rerank_max_candidates == 4

    with pytest.raises(ValueError, match="joint_rerank_lambda"):
        eval_cli_helpers.validate_decoding_knobs(
            alpha=0.0,
            center=0.25,
            nk_temp=1.0,
            slot_gate=0.0,
            slot_gate_width=0.1,
            rate_control_bands="v4",
            joint_rerank_lambda=-0.1,
        )
    with pytest.raises(ValueError, match="joint_rerank_top_m"):
        eval_cli_helpers.validate_decoding_knobs(
            alpha=0.0,
            center=0.25,
            nk_temp=1.0,
            slot_gate=0.0,
            slot_gate_width=0.1,
            rate_control_bands="v4",
            joint_rerank_top_m=0,
        )
    with pytest.raises(ValueError, match="joint_rerank_low"):
        eval_cli_helpers.validate_decoding_knobs(
            alpha=0.0,
            center=0.25,
            nk_temp=1.0,
            slot_gate=0.0,
            slot_gate_width=0.1,
            rate_control_bands="v4",
            threshold=0.5,
            joint_rerank_lambda=0.35,
            joint_rerank_low=0.55,
            joint_rerank_high=0.65,
        )
    with pytest.raises(ValueError, match="joint_rerank_max_candidates"):
        eval_cli_helpers.validate_decoding_knobs(
            alpha=0.0,
            center=0.25,
            nk_temp=1.0,
            slot_gate=0.0,
            slot_gate_width=0.1,
            rate_control_bands="v4",
            joint_rerank_max_candidates=9,
        )


def test_preset_stage1_extra_kwargs_accepts_joint_rerank_keys() -> None:
    expected = {
        "joint_rerank_lambda",
        "joint_rerank_top_m",
        "joint_rerank_low",
        "joint_rerank_high",
        "joint_rerank_max_candidates",
    }
    assert expected.issubset(generator_presets.VALID_STAGE1_EXTRA_KEYS)

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        ckpt = root / "m.pt"
        ckpt.write_bytes(b"ckpt")
        manifest = root / "p.json"
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "name": "jr",
                    "version": "v1",
                    "description": "test",
                    "stage1": {
                        "models": [{"path": "m.pt", "weight": 1.0}],
                        "threshold": 0.5,
                        "extra_kwargs": {
                            "joint_rerank_lambda": 0.35,
                            "joint_rerank_top_m": 2,
                            "joint_rerank_low": 0.35,
                            "joint_rerank_high": 0.65,
                            "joint_rerank_max_candidates": 8,
                        },
                    },
                    "stage2": {
                        "models": [{"path": "m.pt", "weight": 1.0}],
                        "decoding": {},
                    },
                }
            ),
            encoding="utf-8",
        )
        preset = generator_presets.load_preset(manifest)
        gen_kw = preset_loading.preset_generate_kwargs(preset)
        gen_sig = inspect.signature(generator.generate_output_data).parameters
        assert expected.isdisjoint(gen_kw.keys())
        assert set(gen_kw.keys()).issubset(gen_sig.keys())

        cli_defaults = preset_loading.preset_cli_defaults(preset, base_dir=root)
        assert expected.isdisjoint(cli_defaults.keys())

        parser = eval_cli.build_parser()
        args = parser.parse_args(["--training_index_paths", "dummy.json"])
        preset_loading.apply_preset_to_cli_args(
            args, preset, parser=parser, argv=[], base_dir=root
        )
        assert args.joint_rerank_lambda == pytest.approx(0.35)
        assert args.joint_rerank_top_m == 2
        assert args.joint_rerank_low == pytest.approx(0.35)
        assert args.joint_rerank_high == pytest.approx(0.65)
        assert args.joint_rerank_max_candidates == 8

        minimal_parser = argparse.ArgumentParser()
        minimal_args = minimal_parser.parse_args([])
        preset_loading.apply_preset_to_cli_args(
            minimal_args, preset, parser=minimal_parser, argv=[], base_dir=root
        )
        for k in expected:
            assert not hasattr(minimal_args, k)


def test_lambda_zero_bit_exact_parity_skips_rerank() -> None:
    grid = _make_grid(10)
    probs = np.full((10, stage1_constants.N_SLOTS), 0.05, dtype=np.float32)
    probs[1, 0] = 0.90
    probs[1, 12] = 0.48
    base_onsets = np.array([0.5], dtype=np.float64)
    hp = np.array([0.2], dtype=np.float32)
    chart = e2e_eval.E2eChartGroundTruth(
        song_key="s1",
        normalized_id="s1",
        difficulty="challenge",
        meter=10,
        gt_times_sec=base_onsets,
        gt_arrow_codes=np.array([64], dtype=np.int64),
        n_gt_beats=10,
        target_density=1.0,
        gt_beats=np.array([1.0], dtype=np.float64),
    )
    cfg = e2e_eval.E2eDecodingConfig(joint_rerank_lambda=0.0)
    with mock.patch.object(
        joint_rerank_scorer, "rerank_chart_onsets", autospec=True
    ) as mock_rerank:
        out_o, out_hp, out_he, out_jp, out_sp = (
            joint_rerank_scorer.maybe_rerank_and_align_chart(
                mode=e2e_eval.MODE_E2E,
                cfg=cfg,
                chart_idx=0,
                chart=chart,
                song_audio_path="dummy.wav",
                grid=grid,
                arrow_model=None,
                preloaded=None,
                mode_slot_grids=[probs],
                orig_onsets=base_onsets,
                hp_i=hp,
                he_i=None,
                jp_i=None,
                sp_i=None,
            )
        )
    mock_rerank.assert_not_called()
    assert out_o is base_onsets
    assert out_hp is hp
    assert out_he is None and out_jp is None and out_sp is None


def test_tiny_stage2_ensemble_scorer_top_m_and_onset_adjustment() -> None:
    grid = _make_grid(10, bpm=120.0)
    probs = np.full((10, stage1_constants.N_SLOTS), 0.05, dtype=np.float32)
    # Confident gap onset before the active window + ambiguous slot in window 1.
    probs[0, 0] = 0.95
    probs[8, 0] = 0.90
    probs[8, 12] = 0.49  # borderline below 0.50 -> candidate to add
    base_onsets = np.array([0.0, 4.0], dtype=np.float64)

    m_low = _make_tiny_selection_wrapper(seed=1)
    m_hi = _make_tiny_selection_wrapper(seed=2)
    m_mid = _make_tiny_selection_wrapper(seed=3)
    call_counts = [0, 0, 0]

    def _wrap_forward(
        wrapper: arrow_models.SelectionArrowModelWrapper, idx: int
    ) -> None:
        orig_fwd = wrapper.model.forward

        def _counted(*args: object, **kwargs: object) -> object:
            call_counts[idx] += 1
            return orig_fwd(*args, **kwargs)

        wrapper.model.forward = _counted  # type: ignore[method-assign]

    for idx, w in enumerate((m_low, m_hi, m_mid)):
        _wrap_forward(w, idx)

    ens = arrow_models.SelectionEnsembleArrowModelWrapper(
        members=(m_low, m_hi, m_mid),
        weights=(0.1, 0.7, 0.2),
        blend_mode="probs",
    )

    new_onsets, res = joint_rerank_scorer.rerank_chart_onsets(
        probs,
        base_onsets,
        beat_grid=grid,
        arrow_model=ens,
        audio_path="dummy.wav",
        difficulty="challenge",
        meter=10,
        target_density=1.0,
        preloaded_audio=None,
        threshold=0.5,
        lambda_s2=0.35,
        top_m=2,
        p_low=0.35,
        p_high=0.65,
        max_candidates=8,
        precision="fp32",
        device="cpu",
    )
    assert res is not None
    assert res.active_windows == 1
    assert res.n_illegal_holds == 0
    assert call_counts[0] == 0
    assert call_counts[1] > 0
    assert call_counts[2] > 0
    assert np.all(np.isfinite(new_onsets))
    assert np.all(np.diff(new_onsets) > 0.0)

    # Also verify a strong Stage-2 preference actually flips the borderline onset.
    m_single = _make_tiny_selection_wrapper(seed=4)
    orig_call = m_single.model.forward

    def _prefer_add(*args: object, **kwargs: object) -> object:
        out = orig_call(*args, **kwargs)
        base_lg = out["logits"] if isinstance(out, dict) else out
        logits = torch.zeros_like(base_lg)
        # Step 0 (gap) and step 1 (beat 8.0) stay flat; step 2 (slot 12, beat 8.25)
        # is strongly peaked on R tap (code 1), rewarding the candidate that adds it.
        if base_lg.shape[1] >= 3:
            logits[:, 2, :] = -20.0
            logits[:, 2, 1] = 20.0
        if isinstance(out, dict):
            return {**out, "logits": logits}
        return logits

    m_single.model.forward = _prefer_add  # type: ignore[method-assign]
    adj_onsets, adj_res = joint_rerank_scorer.rerank_chart_onsets(
        probs,
        base_onsets,
        beat_grid=grid,
        arrow_model=m_single,
        audio_path="dummy.wav",
        difficulty="challenge",
        meter=10,
        target_density=1.0,
        threshold=0.5,
        lambda_s2=0.35,
        top_m=2,
        p_low=0.35,
        p_high=0.65,
        max_candidates=8,
        precision="fp32",
        device="cpu",
    )
    assert adj_res is not None
    assert adj_res.n_illegal_holds == 0
    assert adj_res.n_added == 1
    assert adj_onsets.shape[0] == base_onsets.shape[0] + 1
    assert np.any(np.isclose(adj_onsets, 4.125, atol=1e-6))

    # Aux alignment preserves kept slots and samples slot_prob_grid for added slot.
    hp = np.array([0.8, 0.2], dtype=np.float32)
    sp = np.array([0.95, 0.90], dtype=np.float32)
    hp_al = joint_rerank_scorer.align_reranked_aux_probs(base_onsets, adj_onsets, hp)
    sp_al = joint_rerank_scorer.align_reranked_aux_probs(
        base_onsets, adj_onsets, sp, slot_prob_grid=probs, beat_grid=grid
    )
    assert hp_al is not None and hp_al.shape == adj_onsets.shape
    assert hp_al[0] == pytest.approx(0.8)
    assert hp_al[1] == pytest.approx(0.2)
    assert hp_al[2] == pytest.approx(0.0)
    assert sp_al is not None and sp_al.shape == adj_onsets.shape
    assert sp_al[2] == pytest.approx(0.49, abs=1e-4)


def test_noop_guards_and_stage1_cache_slot_prob_grid_roundtrip() -> None:
    grid = _make_grid(4)
    base_onsets = np.array([0.0, 0.5], dtype=np.float64)
    no_ambig = np.full((4, stage1_constants.N_SLOTS), 0.05, dtype=np.float32)
    no_ambig[0, 0] = 0.95
    m_single = _make_tiny_selection_wrapper(seed=5)

    out_none, res_none = joint_rerank_scorer.rerank_chart_onsets(
        None,
        base_onsets,
        beat_grid=grid,
        arrow_model=m_single,
        audio_path="dummy.wav",
        difficulty="challenge",
        meter=10,
        target_density=1.0,
        lambda_s2=0.35,
    )
    assert res_none is None and np.array_equal(out_none, base_onsets)

    out_no_mdl, res_no_mdl = joint_rerank_scorer.rerank_chart_onsets(
        no_ambig,
        base_onsets,
        beat_grid=grid,
        arrow_model=None,
        audio_path="dummy.wav",
        difficulty="challenge",
        meter=10,
        target_density=1.0,
        lambda_s2=0.35,
    )
    assert res_no_mdl is None and np.array_equal(out_no_mdl, base_onsets)

    out_no_ambig, res_no_ambig = joint_rerank_scorer.rerank_chart_onsets(
        no_ambig,
        base_onsets,
        beat_grid=grid,
        arrow_model=m_single,
        audio_path="dummy.wav",
        difficulty="challenge",
        meter=10,
        target_density=1.0,
        lambda_s2=0.35,
    )
    assert res_no_ambig is None and np.array_equal(out_no_ambig, base_onsets)

    # PreloadedSelectionAudio single-model lookup handles both dict and dataclass.
    aud = np.zeros((40, 8), dtype=np.float32)
    preload = selection_audio.PreloadedSelectionAudio(
        sel_pair=None, sel_ens=None, song_audio=aud, song_audio_map=None
    )
    exp = _make_tiny_selection_wrapper(seed=6, use_audio=True).experiment
    assert joint_rerank_scorer._resolve_member_song_audio(exp, preload) is aud

    with tempfile.TemporaryDirectory() as tmp:
        cache = e2e_eval.E2eStage1Cache(tmp, onset_fingerprint="fp")
        cache.save_slot_prob_grid(
            no_ambig,
            song_key="s",
            difficulty="challenge",
            meter=10,
            target_density=1.0,
            beat_mode=e2e_eval.MODE_E2E,
            beat_times=grid.beat_times,
        )
        loaded = cache.load_slot_prob_grid(
            song_key="s",
            difficulty="challenge",
            meter=10,
            target_density=1.0,
            beat_mode=e2e_eval.MODE_E2E,
            beat_times=grid.beat_times,
        )
        assert loaded is not None
        assert loaded.shape == no_ambig.shape
        np.testing.assert_allclose(loaded, no_ambig)


def test_truncated_history_preserves_hold_state_and_target_density() -> None:
    from stepcovnet.generator import joint_rerank_types

    # Panel 0 hold starts at step 0 (quaternary '2000' -> code 128), then idle steps.
    hold_start_code = 2 * (4**3)
    raw_hc = np.array([hold_start_code, 0, 0, 0], dtype=np.int64)
    raw_hb = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    pre_hb = joint_rerank_scorer._resolve_pre_trunc_hold_bits(
        raw_hc, keep=2, init_hold_bits=1
    )
    assert pre_hb == 1
    hs = joint_rerank_scorer._causal_hold_states_with_init(raw_hc[-2:], pre_hb)
    assert np.all(hs[:, 0] == 1.0)
    assert np.all(hs[:, 1:] == 0.0)

    # Hold started before truncation on panel 0 stays active inside SelectionChart.
    chart = joint_rerank_scorer._build_candidate_chart(
        song_key="s",
        audio_path="a.wav",
        difficulty="challenge",
        meter=10,
        bpm_f=120.0,
        target_density=4.25,
        hist_times=raw_hb[-2:] * 0.5,
        hist_beats=raw_hb[-2:],
        hist_codes=raw_hc[-2:],
        win_times=np.array([1.0, 1.25], dtype=np.float64),
        win_beats=np.array([2.0, 2.5], dtype=np.float64),
        song_audio=None,
        use_foot_stance=False,
        use_panel_recency=False,
        init_hold_bits=pre_hb,
    )
    assert chart.density == pytest.approx(4.25)
    assert np.all(chart.hold_states[:, 0] == 1.0)

    # Pre-truncated history with non-zero init_hold_bits and empty tail (keep=0).
    assert (
        joint_rerank_scorer._resolve_pre_trunc_hold_bits(
            np.array([0, 0], dtype=np.int64), keep=2, init_hold_bits=1
        )
        == 1
    )
    assert (
        joint_rerank_scorer._resolve_pre_trunc_hold_bits(
            raw_hc, keep=0, init_hold_bits=3
        )
        == 3
    )
    # Pre-truncated history whose first event on panel 0 is a hold_end (quaternary '3000' -> 192).
    hold_end_code = 3 * (4**3)
    assert (
        joint_rerank_scorer._resolve_pre_trunc_hold_bits(
            np.array([0, hold_end_code, 0], dtype=np.int64), keep=3, init_hold_bits=0
        )
        == 1
    )

    # Verify build_stage2_window_scorer passes preserved hold_states after truncation.
    wrapper = _make_tiny_selection_wrapper(seed=9)
    seen_charts: list[object] = []

    def _capture_batch(_mdl: object, charts: list[object], _exp: object, **_kw: object):
        seen_charts.extend(charts)
        return [
            np.zeros((len(c.beats), s2_constants.N_ARROW_CLASSES), np.float32)
            for c in charts
        ]  # type: ignore[attr-defined]

    with mock.patch.object(
        joint_rerank_scorer.batch_dispatch,
        "predict_charts_logits_batched",
        side_effect=_capture_batch,
        autospec=True,
    ):
        scorer = joint_rerank_scorer.build_stage2_window_scorer(
            wrapper,
            audio_path="dummy.wav",
            bpm=120.0,
            beat_grid=_make_grid(8, bpm=120.0),
            difficulty="challenge",
            meter=10,
            target_density=4.25,
            max_history_steps=2,
            device="cpu",
        )
        assert scorer is not None
        scorer(
            [np.array([0])],
            [np.array([2.0])],
            [np.array([1.0])],
            raw_hc,
            raw_hb,
            raw_hb * 0.5,
            init_hold_bits=1,
        )
    assert len(seen_charts) == 1
    sc = seen_charts[0]
    assert sc.density == pytest.approx(4.25)  # type: ignore[attr-defined]
    assert np.all(sc.hold_states[:, 0] == 1.0)  # type: ignore[attr-defined]

    # Verify _apply_window_deltas_to_onsets uses local slot spacing and dedups adds.
    # At 240 BPM (0.25s/beat, 48 slots/beat), slot spacing is ~5.2ms (tol ~2.65ms).
    slot_times = np.arange(16, dtype=np.float64) * (0.25 / 48.0)
    base_mask = np.zeros((1, 16), dtype=bool)
    sel_mask = np.zeros((1, 16), dtype=bool)
    base_mask[0, 2] = True  # slot 2 dropped; base onset is 20ms away -> must NOT drop!
    sel_mask[0, 4] = (
        True  # slot 4 added; base onset is already at slot 4 + 0.5ms -> dedup!
    )
    rr = joint_rerank_types.RerankResult(
        selected_mask=sel_mask,
        base_mask=base_mask,
        active_windows=1,
        total_windows=1,
        candidates_evaluated=2,
        n_added=1,
        n_dropped=1,
        density_ratio=1.0,
        n_illegal_holds=0,
        window_results=(),
    )
    far_base = np.sort(
        np.array([slot_times[2] + 0.020, slot_times[4] + 0.0005], dtype=np.float64)
    )
    out = joint_rerank_scorer._apply_window_deltas_to_onsets(far_base, rr, slot_times)
    # 20ms offset not dropped under ~2.65ms local tol; near-duplicate add skipped.
    np.testing.assert_array_equal(out, far_base)
    # True sub-half-slot match IS dropped cleanly.
    exact_base = np.array([slot_times[2] + 0.001, slot_times[4] + 0.0005])
    out_drop = joint_rerank_scorer._apply_window_deltas_to_onsets(
        exact_base, rr, slot_times
    )
    np.testing.assert_array_equal(out_drop, np.array([slot_times[4] + 0.0005]))


def test_resolve_member_song_audio_warns_on_missing_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    exp = _make_tiny_selection_wrapper(seed=6, use_audio=True).experiment
    with caplog.at_level("WARNING", logger=joint_rerank_scorer.__name__):
        assert joint_rerank_scorer._resolve_member_song_audio(exp, {}) is None
    assert any("missing" in r.message for r in caplog.records)
    caplog.clear()
    preload = selection_audio.PreloadedSelectionAudio(
        sel_pair=None,
        sel_ens=None,
        song_audio=np.zeros((4, 4), dtype=np.float32),
        song_audio_map={"other_key": np.zeros((4, 4), dtype=np.float32)},
    )
    with caplog.at_level("WARNING", logger=joint_rerank_scorer.__name__):
        assert joint_rerank_scorer._resolve_member_song_audio(exp, preload) is None
    assert any("missing" in r.message for r in caplog.records)


def test_maybe_rerank_and_align_chart_forwards_device() -> None:
    grid = _make_grid(4)
    probs = np.full((4, stage1_constants.N_SLOTS), 0.05, dtype=np.float32)
    base_onsets = np.array([0.0], dtype=np.float64)
    chart = e2e_eval.E2eChartGroundTruth(
        song_key="s1",
        normalized_id="s1",
        difficulty="challenge",
        meter=10,
        gt_times_sec=base_onsets,
        gt_arrow_codes=np.array([64], dtype=np.int64),
        n_gt_beats=4,
        target_density=1.0,
        gt_beats=np.array([0.0], dtype=np.float64),
    )
    cfg = e2e_eval.E2eDecodingConfig(joint_rerank_lambda=0.35)
    with mock.patch.object(
        joint_rerank_scorer,
        "rerank_chart_onsets",
        return_value=(base_onsets, None),
        autospec=True,
    ) as mock_rr:
        joint_rerank_scorer.maybe_rerank_and_align_chart(
            mode=e2e_eval.MODE_E2E,
            cfg=cfg,
            chart_idx=0,
            chart=chart,
            song_audio_path="dummy.wav",
            grid=grid,
            arrow_model=None,
            preloaded=None,
            mode_slot_grids=[probs],
            orig_onsets=base_onsets,
            hp_i=None,
            he_i=None,
            jp_i=None,
            sp_i=None,
            device="cuda:0",
        )
    mock_rr.assert_called_once()
    assert mock_rr.call_args.kwargs["device"] == "cuda:0"


def test_joint_rerank_scorer_remaining_edge_branches() -> None:
    grid = _make_grid(4, bpm=120.0)
    probs = np.full((4, stage1_constants.N_SLOTS), 0.05, dtype=np.float32)
    probs[1, 0] = 0.49  # ambiguous slot
    base_onsets = np.array([0.0], dtype=np.float64)

    # Empty ensemble returns None scorer.
    empty_ens = arrow_models.SelectionEnsembleArrowModelWrapper(
        members=(), weights=(), blend_mode="probs"
    )
    assert (
        joint_rerank_scorer.build_stage2_window_scorer(
            empty_ens,
            audio_path="dummy.wav",
            bpm=120.0,
            beat_grid=grid,
            difficulty="challenge",
            meter=10,
            target_density=1.0,
        )
        is None
    )
    # None arrow_model returns None scorer.
    assert (
        joint_rerank_scorer.build_stage2_window_scorer(
            None,
            audio_path="dummy.wav",
            bpm=120.0,
            beat_grid=grid,
            difficulty="challenge",
            meter=10,
            target_density=1.0,
        )
        is None
    )

    # Audio-requiring model with missing preloaded audio returns None -> rerank no-op.
    audio_mdl = _make_tiny_selection_wrapper(seed=1, use_audio=True)
    out_na, res_na = joint_rerank_scorer.rerank_chart_onsets(
        probs,
        base_onsets,
        beat_grid=grid,
        arrow_model=audio_mdl,
        audio_path="dummy.wav",
        difficulty="challenge",
        meter=10,
        target_density=1.0,
        preloaded_audio=None,
        lambda_s2=0.35,
    )
    assert res_na is None and np.array_equal(out_na, base_onsets)

    # Bad grid shape returns base_onsets, None.
    out_bad, res_bad = joint_rerank_scorer.rerank_chart_onsets(
        np.zeros((2, 3), dtype=np.float32),
        base_onsets,
        beat_grid=grid,
        arrow_model=audio_mdl,
        audio_path="dummy.wav",
        difficulty="challenge",
        meter=10,
        target_density=1.0,
        lambda_s2=0.35,
    )
    assert res_bad is None and np.array_equal(out_bad, base_onsets)

    # Dict preloaded audio lookup hit.
    key = selection_audio.selection_audio_cache_key(audio_mdl.experiment)
    aud_arr = np.zeros((20, 8), dtype=np.float32)
    assert (
        joint_rerank_scorer._resolve_member_song_audio(
            audio_mdl.experiment, {key: aud_arr}
        )
        is aud_arr
    )
    # song_audio_map hit.
    preload_map = selection_audio.PreloadedSelectionAudio(
        sel_pair=None, sel_ens=None, song_audio=None, song_audio_map={key: aud_arr}
    )
    assert (
        joint_rerank_scorer._resolve_member_song_audio(
            audio_mdl.experiment, preload_map
        )
        is aud_arr
    )

    # _beats_to_times: empty, beat_grid=None, out-of-range high and low beats.
    assert joint_rerank_scorer._beats_to_times(grid, np.array([]), 120.0).size == 0
    np.testing.assert_allclose(
        joint_rerank_scorer._beats_to_times(None, np.array([1.0, 2.0]), 120.0),
        [0.5, 1.0],
    )
    ext = joint_rerank_scorer._beats_to_times(
        grid, np.array([-1.0, 10.0], dtype=np.float64), 120.0
    )
    assert ext[0] < 0.0 and ext[1] > float(grid.beat_times_with_end[-1])

    # _advance_hold_bits ignores out-of-range code; _resolve_pre_trunc_hold_bits with invalid codes.
    assert (
        joint_rerank_scorer._advance_hold_bits(np.array([-1, 999], dtype=np.int64), 2)
        == 2
    )
    assert (
        joint_rerank_scorer._resolve_pre_trunc_hold_bits(
            np.array([-1, -2], dtype=np.int64), keep=2, init_hold_bits=5
        )
        == 5
    )
    # _causal_hold_states_with_init ignores out-of-range code.
    hs_oob = joint_rerank_scorer._causal_hold_states_with_init(
        np.array([999], dtype=np.int64), 1
    )
    assert hs_oob.shape == (1, 4) and hs_oob[0, 0] == 1.0
    # _log_softmax_2d empty array.
    assert joint_rerank_scorer._log_softmax_2d(np.zeros((0, 4))).shape == (0, 4)

    # Window scorer edge cases: empty candidates, all-empty windows, device=str, window_times=None.
    m_single = _make_tiny_selection_wrapper(seed=7)
    with mock.patch.object(
        joint_rerank_scorer.arrow_models,
        "model_device",
        return_value="cpu",
        autospec=True,
    ):
        scorer = joint_rerank_scorer.build_stage2_window_scorer(
            m_single,
            audio_path="dummy.wav",
            bpm=120.0,
            beat_grid=grid,
            difficulty="challenge",
            meter=10,
            target_density=1.0,
            device=None,
        )
    assert scorer is not None
    assert (
        scorer(
            [],
            [],
            None,
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float64),
            None,
            0,
        )
        == []
    )
    empty_outs = scorer(
        [np.zeros((0,), dtype=np.int64)],
        [np.zeros((0,), dtype=np.float64)],
        None,
        np.zeros((0,), dtype=np.int64),
        np.zeros((0,), dtype=np.float64),
        None,
        0,
    )
    assert len(empty_outs) == 1

    # maybe_rerank_and_align_chart when rerank_chart_onsets actually adds a slot.
    chart = e2e_eval.E2eChartGroundTruth(
        song_key="s1",
        normalized_id="s1",
        difficulty="challenge",
        meter=10,
        gt_times_sec=base_onsets,
        gt_arrow_codes=np.array([64], dtype=np.int64),
        n_gt_beats=4,
        target_density=1.0,
        gt_beats=np.array([0.0], dtype=np.float64),
    )
    from stepcovnet.generator import joint_rerank_types

    rr_add = joint_rerank_types.RerankResult(
        selected_mask=np.array([True, True], dtype=bool),
        base_mask=np.array([True, False], dtype=bool),
        active_windows=1,
        total_windows=1,
        candidates_evaluated=2,
        n_added=1,
        n_dropped=0,
        density_ratio=2.0,
        n_illegal_holds=0,
        window_results=(),
    )
    with mock.patch.object(
        joint_rerank_scorer,
        "rerank_chart_onsets",
        return_value=(np.array([0.0, 0.5], dtype=np.float64), rr_add),
        autospec=True,
    ):
        new_o, hp_o, he_o, jp_o, sp_o = (
            joint_rerank_scorer.maybe_rerank_and_align_chart(
                mode=e2e_eval.MODE_E2E,
                cfg=e2e_eval.E2eDecodingConfig(joint_rerank_lambda=0.35),
                chart_idx=0,
                chart=chart,
                song_audio_path="dummy.wav",
                grid=grid,
                arrow_model=m_single,
                preloaded=None,
                mode_slot_grids=[probs],
                orig_onsets=base_onsets,
                hp_i=np.array([0.5], dtype=np.float32),
                he_i=np.array([0.4], dtype=np.float32),
                jp_i=np.array([0.3], dtype=np.float32),
                sp_i=np.array([0.9], dtype=np.float32),
            )
        )
    assert new_o.shape == (2,)
    assert (
        hp_o is not None and he_o is not None and jp_o is not None and sp_o is not None
    )


def test_joint_rerank_forwards_stems48_and_chroma_without_warnings() -> None:
    import types as py_types
    import warnings

    torch.manual_seed(11)
    exp = s2_config.SelectionExperimentConfig(
        dataset=s2_config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=s2_constants.AUDIO_TYPE_NONE,
            context_len=16,
            use_drum_local_sim_input=True,
            use_chroma_contour_sim_input=True,
        ),
        model=s2_config.SelectionModelConfig(
            model_type=s2_constants.MODEL_TYPE_K4_ITGPT,
            d_model=16,
            n_heads=2,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
            dropout_rate=0.0,
        ),
        run=s2_config.SelectionRunConfig(),
    )
    mdl = s2_models.build_selection_model(exp).eval()
    with torch.no_grad():
        for name, param in mdl.named_parameters():
            if "film" in name:
                param.normal_(std=0.25)
    wrapper = arrow_models.SelectionArrowModelWrapper(model=mdl, experiment=exp)
    grid = _make_grid(6, bpm=120.0)
    rng = np.random.default_rng(77)
    stems_a = rng.uniform(0.1, 1.0, size=(6, 48, 36)).astype(np.float16)
    stems_zero = np.zeros_like(stems_a)
    chroma_a = rng.uniform(0.1, 1.0, size=(12, 300)).astype(np.float32)
    chroma_zero = np.zeros_like(chroma_a)
    preloaded_with_chroma = selection_audio.PreloadedSelectionAudio(
        sel_pair=(mdl, exp),
        sel_ens=None,
        song_audio=None,
        song_audio_map=None,
        chroma=chroma_a,
    )
    duck_preloaded = py_types.SimpleNamespace(chroma=chroma_a)

    # build_stage2_window_scorer uses preloaded_audio.chroma fallback (dataclass + duck-typed)
    # and explicit stems48_44k / chroma overrides without emitting RuntimeWarnings even when
    # disallow_sibling_stems48=False and disallow_sibling_chroma=False.
    scorer_a = joint_rerank_scorer.build_stage2_window_scorer(
        wrapper,
        audio_path="/nonexistent/unseen.mp3",
        bpm=120.0,
        beat_grid=grid,
        difficulty="challenge",
        meter=10,
        target_density=1.0,
        preloaded_audio=preloaded_with_chroma,
        precision="fp32",
        device="cpu",
        stems48_44k=stems_a,
        disallow_sibling_stems48=False,
        disallow_sibling_chroma=False,
    )
    scorer_duck = joint_rerank_scorer.build_stage2_window_scorer(
        wrapper,
        audio_path="/nonexistent/unseen.mp3",
        bpm=120.0,
        beat_grid=grid,
        difficulty="challenge",
        meter=10,
        target_density=1.0,
        preloaded_audio=duck_preloaded,  # type: ignore[arg-type]
        precision="fp32",
        device="cpu",
        stems48_44k=stems_a,
        disallow_sibling_stems48=False,
        disallow_sibling_chroma=False,
    )
    scorer_explicit = joint_rerank_scorer.build_stage2_window_scorer(
        wrapper,
        audio_path="/nonexistent/unseen.mp3",
        bpm=120.0,
        beat_grid=grid,
        difficulty="challenge",
        meter=10,
        target_density=1.0,
        preloaded_audio=None,
        precision="fp32",
        device="cpu",
        stems48_44k=stems_a,
        disallow_sibling_stems48=False,
        chroma=chroma_a,
        disallow_sibling_chroma=False,
    )
    scorer_zero_stems = joint_rerank_scorer.build_stage2_window_scorer(
        wrapper,
        audio_path="/nonexistent/unseen.mp3",
        bpm=120.0,
        beat_grid=grid,
        difficulty="challenge",
        meter=10,
        target_density=1.0,
        preloaded_audio=None,
        precision="fp32",
        device="cpu",
        stems48_44k=stems_zero,
        disallow_sibling_stems48=False,
        chroma=chroma_a,
        disallow_sibling_chroma=False,
    )
    scorer_zero_chroma = joint_rerank_scorer.build_stage2_window_scorer(
        wrapper,
        audio_path="/nonexistent/unseen.mp3",
        bpm=120.0,
        beat_grid=grid,
        difficulty="challenge",
        meter=10,
        target_density=1.0,
        preloaded_audio=preloaded_with_chroma,
        precision="fp32",
        device="cpu",
        stems48_44k=stems_a,
        disallow_sibling_stems48=False,
        chroma=chroma_zero,
        disallow_sibling_chroma=False,
    )
    assert (
        scorer_a is not None
        and scorer_duck is not None
        and scorer_explicit is not None
        and scorer_zero_stems is not None
        and scorer_zero_chroma is not None
    )
    w_slots = [np.array([0, 24, 48, 72], dtype=np.int64)]
    w_beats = [np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)]
    w_times = [np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float64)]
    empty_i = np.zeros((0,), dtype=np.int64)
    empty_f = np.zeros((0,), dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        out_a = scorer_a(w_slots, w_beats, w_times, empty_i, empty_f, empty_f, 0)
        out_duck = scorer_duck(w_slots, w_beats, w_times, empty_i, empty_f, empty_f, 0)
        out_exp = scorer_explicit(
            w_slots, w_beats, w_times, empty_i, empty_f, empty_f, 0
        )
        out_zs = scorer_zero_stems(
            w_slots, w_beats, w_times, empty_i, empty_f, empty_f, 0
        )
        out_zc = scorer_zero_chroma(
            w_slots, w_beats, w_times, empty_i, empty_f, empty_f, 0
        )
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    np.testing.assert_allclose(out_a[0].step_logprobs, out_duck[0].step_logprobs)
    np.testing.assert_allclose(out_a[0].step_logprobs, out_exp[0].step_logprobs)
    assert not np.allclose(out_a[0].step_logprobs, out_zs[0].step_logprobs, atol=1e-6)
    assert not np.allclose(out_a[0].step_logprobs, out_zc[0].step_logprobs, atol=1e-6)

    # Unmocked end-to-end maybe_rerank_and_align_chart -> rerank_chart_onsets ->
    # build_stage2_window_scorer forwards stems48_44k and chroma with zero warnings.
    probs = np.full((6, stage1_constants.N_SLOTS), 0.05, dtype=np.float32)
    probs[0, 0] = 0.95
    probs[1, 0] = 0.49
    base_onsets = np.array([0.0], dtype=np.float64)
    chart = e2e_eval.E2eChartGroundTruth(
        song_key="s1",
        normalized_id="s1",
        difficulty="challenge",
        meter=10,
        gt_times_sec=base_onsets,
        gt_arrow_codes=np.array([64], dtype=np.int64),
        n_gt_beats=6,
        target_density=1.0,
        gt_beats=np.array([0.0], dtype=np.float64),
    )
    with warnings.catch_warnings(record=True) as caught_e2e:
        warnings.simplefilter("always", RuntimeWarning)
        new_o, _hp, _he, _jp, _sp = joint_rerank_scorer.maybe_rerank_and_align_chart(
            mode=e2e_eval.MODE_E2E,
            cfg=e2e_eval.E2eDecodingConfig(
                joint_rerank_lambda=0.35,
                selection_precision="fp32",
            ),
            chart_idx=0,
            chart=chart,
            song_audio_path="/nonexistent/unseen.mp3",
            grid=grid,
            arrow_model=wrapper,
            preloaded=preloaded_with_chroma,
            mode_slot_grids=[probs],
            orig_onsets=base_onsets,
            hp_i=None,
            he_i=None,
            jp_i=None,
            sp_i=None,
            device="cpu",
            stems48_44k=stems_a,
            disallow_sibling_stems48=False,
            chroma=chroma_a,
            disallow_sibling_chroma=False,
        )
    assert [w for w in caught_e2e if issubclass(w.category, RuntimeWarning)] == []
    assert new_o.ndim == 1 and new_o.size >= 1
