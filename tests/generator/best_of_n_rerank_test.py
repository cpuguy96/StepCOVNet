from __future__ import annotations

import warnings
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking
from stepcovnet.generator import (
    arrow_models,
    pack_decode,
    selection_audio,
)
from stepcovnet.generator import best_of_n_rerank as musicality_rerank
from stepcovnet.musicality import verifier as musicality_verifier
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import constants, models
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2.evaluation import sampling


def _code(row: str) -> int:
    mapping = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 2}
    return sum(mapping[ch] * (4 ** (3 - idx)) for idx, ch in enumerate(row))


def _build_tiny_itgpt_model() -> tuple[
    torch.nn.Module, selection_config.SelectionExperimentConfig
]:
    torch.manual_seed(0)
    exp = selection_config.SelectionExperimentConfig(
        dataset=selection_config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="none",
            context_len=32,
        ),
        model=selection_config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=16,
            n_heads=2,
            n_layers=1,
            dropout_rate=0.0,
        ),
        run=selection_config.SelectionRunConfig(),
    )
    mdl = models.build_selection_model(exp).eval()
    return mdl, exp


def test_step_chosen_logp_and_collector_scopes() -> None:
    assert sampling.get_active_step_logp_collector() is None
    assert sampling.get_active_pack_logp_collector() is None
    dummy_stats = sampling.CandidateLogpStats(
        mean_step_logp=-0.5,
        mean_kind_logp=-0.2,
        mean_excess_logp=0.1,
        kind_cal_l1=0.03,
    )
    with sampling.step_logp_collector_scope() as buf:
        assert sampling.get_active_step_logp_collector() is buf
        buf.append(dummy_stats)
    assert sampling.get_active_step_logp_collector() is None
    with sampling.pack_logp_collector_scope() as pbuf:
        assert sampling.get_active_pack_logp_collector() is pbuf
        pbuf.append(dummy_stats)
    assert sampling.get_active_pack_logp_collector() is None

    logits = np.array([0.0, 0.0, 2.0, -np.inf, -1e9], dtype=np.float64)
    lp2 = sampling.step_chosen_logp(logits, 2)
    expected = 2.0 - np.log(2.0 + np.exp(2.0))
    assert lp2 == pytest.approx(expected)
    assert sampling.step_chosen_logp(logits, 3) == -20.0
    assert sampling.step_chosen_logp(logits, 4) == -20.0
    assert sampling.step_chosen_logp(logits, 99) == -20.0
    assert sampling.step_chosen_logp(np.zeros(0), 0) == -20.0

    # StepLogpAccumulator edge cases: valid steps, malformed/masked steps, empty finalize.
    empty_acc = sampling.StepLogpAccumulator()
    assert empty_acc.finalize() is None
    acc = sampling.StepLogpAccumulator()
    v_logits = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float64)
    v_logits[_code("1000")] = 2.0
    v_logits[_code("1001")] = 0.0
    acc.update(v_logits, _code("1000"))
    acc.update(np.zeros(3), 0)  # malformed length
    acc.update(np.full(constants.N_ARROW_CLASSES, -1e9), _code("1000"))  # all masked
    st = acc.finalize()
    assert st is not None
    assert -20.0 <= st.mean_step_logp <= 0.0
    assert -20.0 <= st.mean_kind_logp <= 0.0
    assert 0.0 <= st.kind_cal_l1 <= 1.0
    # Expected jump/hold mass < 0.5 yields None (no noise on 0-jump/0-hold charts).
    assert st.soft_jump_f1 is None
    assert st.soft_hold_f1 is None

    # High-confidence jump/hold distributions compute Bayes-optimal soft_jump_f1 & soft_hold_f1.
    tap_logits = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float64)
    tap_logits[_code("1000")] = 4.0
    tap_logits[_code("1001")] = -2.0
    tap_logits[_code("2000")] = -2.0
    jmp_logits = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float64)
    jmp_logits[_code("1001")] = 4.0
    jmp_logits[_code("1000")] = -2.0
    hld_logits = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float64)
    hld_logits[_code("2000")] = 4.0
    hld_logits[_code("1000")] = -2.0
    acc_good = sampling.StepLogpAccumulator()
    acc_zero = sampling.StepLogpAccumulator()
    acc_spam = sampling.StepLogpAccumulator()
    for step_logits, good_code in (
        (tap_logits, _code("1000")),
        (jmp_logits, _code("1001")),
        (jmp_logits, _code("1001")),
        (hld_logits, _code("2000")),
        (hld_logits, _code("2000")),
        (tap_logits, _code("1000")),
    ):
        acc_good.update(step_logits, good_code)
        acc_zero.update(step_logits, _code("1000"))
        acc_spam.update(step_logits, _code("1001"))
    st_good = acc_good.finalize()
    st_zero = acc_zero.finalize()
    st_spam = acc_spam.finalize()
    assert st_good is not None and st_zero is not None and st_spam is not None
    assert st_good.soft_jump_f1 is not None and st_good.soft_jump_f1 > 0.9
    assert st_good.soft_hold_f1 is not None and st_good.soft_hold_f1 > 0.9
    assert st_zero.soft_jump_f1 == pytest.approx(0.0)
    assert st_zero.soft_hold_f1 == pytest.approx(0.0)
    assert st_spam.soft_jump_f1 is not None
    assert st_good.soft_jump_f1 > st_spam.soft_jump_f1 > st_zero.soft_jump_f1

    # NaN/+inf/masked/out-of-range inputs emit zero RuntimeWarnings and never dilute kind_cal_l1.
    acc_edge = sampling.StepLogpAccumulator()
    clean_logits = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float64)
    clean_logits[_code("1000")] = 2.0
    clean_logits[_code("0100")] = np.nan
    clean_logits[_code("0010")] = np.inf
    clean_logits[_code("0001")] = -np.inf
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        acc_edge.update(clean_logits, _code("1000"))
        acc_edge.update(clean_logits, -1)
        acc_edge.update(clean_logits, constants.N_ARROW_CLASSES)
        acc_edge.update(clean_logits, _code("0001"))  # masked choice
    assert not caught
    st_edge = acc_edge.finalize()
    assert st_edge is not None
    assert st_edge.kind_cal_l1 == pytest.approx(0.0, abs=1e-9)


def test_real_stage2_logp_collection_across_solo_ensemble_and_serial_fallback() -> None:
    """Unmocked integration test covering solo, distinct-override solo, ensemble, and serial fallback."""
    mdl, exp = _build_tiny_itgpt_model()
    wrap_solo = arrow_models.SelectionArrowModelWrapper(model=mdl, experiment=exp)
    pre_solo = selection_audio.PreloadedSelectionAudio(
        sel_pair=(mdl, exp), sel_ens=None, song_audio=None, song_audio_map=None
    )
    ens = arrow_models.SelectionEnsembleArrowModelWrapper(
        members=(wrap_solo,), weights=(1.0,), blend_mode="probs", meta_stacker=None
    )
    audio_key = selection_audio.selection_audio_cache_key(exp)
    pre_ens = selection_audio.PreloadedSelectionAudio(
        sel_pair=None,
        sel_ens=ens,
        song_audio=None,
        song_audio_map={audio_key: None},
    )
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 8.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0, 2.0, 4.0, 6.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    onsets_a = np.arange(8, dtype=np.float64) * 0.25 + 0.5
    onsets_b = np.arange(6, dtype=np.float64) * 0.25 + 0.5
    specs = [
        (onsets_a, "challenge", 10, 2.0),
        (np.zeros(0, dtype=np.float64), "beginner", 2, 0.5),
        (onsets_b, "hard", 8, 1.5),
    ]

    # 1. Solo freerun path (compile=False, no distinct overrides).
    with sampling.pack_logp_collector_scope() as lp_solo:
        out_solo = pack_decode.decode_pack_arrows_for_onsets(
            specs,
            arrow_model=wrap_solo,
            audio_path="",
            bpm=120,
            beat_grid=grid,
            preloaded_audio=pre_solo,
            selection_greedy=False,
            selection_temperature=1.0,
            selection_top_p=0.95,
            compile_selection_step=False,
            seeds=[11, 12, 13],
        )
    assert len(out_solo) == 3
    assert len(lp_solo) == 3
    assert lp_solo[0] is not None and -20.0 <= lp_solo[0].mean_step_logp <= 0.0
    assert lp_solo[1] is None
    assert lp_solo[2] is not None and -20.0 <= lp_solo[2].mean_step_logp <= 0.0

    # 2. Solo distinct-override path (routes through generate_charts_ensemble_autoregressive_batched).
    with sampling.pack_logp_collector_scope() as lp_solo_ovr:
        pack_decode.decode_pack_arrows_for_onsets(
            specs,
            arrow_model=wrap_solo,
            audio_path="",
            bpm=120,
            beat_grid=grid,
            preloaded_audio=pre_solo,
            selection_greedy=False,
            selection_temperature=1.0,
            selection_top_p=0.95,
            compile_selection_step=False,
            per_chart_decoding=[{"temperature": 1.0}, None, {"temperature": 0.9}],
            seeds=[11, 12, 13],
        )
    assert len(lp_solo_ovr) == 3
    assert lp_solo_ovr[0] is not None and -20.0 <= lp_solo_ovr[0].mean_step_logp <= 0.0
    assert lp_solo_ovr[1] is None
    assert lp_solo_ovr[2] is not None and -20.0 <= lp_solo_ovr[2].mean_step_logp <= 0.0

    # 3. Ensemble batched path + Best-of-N end-to-end without mocking decode_pack!
    direct_n1 = pack_decode.decode_pack_arrows_for_onsets(
        specs,
        arrow_model=ens,
        audio_path="",
        bpm=120,
        beat_grid=grid,
        preloaded_audio=pre_ens,
        selection_greedy=False,
        selection_temperature=1.0,
        selection_top_p=0.95,
        compile_selection_step=False,
        seeds=[21, 22, 23],
    )
    with sampling.pack_logp_collector_scope() as lp_ens:
        out_ens_n1 = musicality_rerank.decode_pack_with_best_of_n(
            specs,
            verifier_config=musicality_verifier.MusicalityVerifierConfig(best_of_n=1),
            arrow_model=ens,
            audio_path="",
            bpm=120,
            beat_grid=grid,
            preloaded_audio=pre_ens,
            selection_greedy=False,
            selection_temperature=1.0,
            selection_top_p=0.95,
            compile_selection_step=False,
            seeds=[21, 22, 23],
        )
    for idx in range(3):
        np.testing.assert_array_equal(out_ens_n1[idx][0], direct_n1[idx][0])
        np.testing.assert_array_equal(out_ens_n1[idx][1], direct_n1[idx][1])
    assert lp_ens[0] is not None and lp_ens[1] is None and lp_ens[2] is not None
    with musicality_rerank.best_of_n_diagnostics_scope() as diags_real:
        out_ens_n3 = musicality_rerank.decode_pack_with_best_of_n(
            specs,
            verifier_config=musicality_verifier.MusicalityVerifierConfig(best_of_n=3),
            arrow_model=ens,
            audio_path="",
            bpm=120,
            beat_grid=grid,
            preloaded_audio=pre_ens,
            selection_greedy=False,
            selection_temperature=1.0,
            selection_top_p=0.95,
            compile_selection_step=False,
            seeds=[21, 22, 23],
        )
    assert len(out_ens_n3) == 3
    assert out_ens_n3[0][1].size == out_ens_n1[0][1].size
    assert out_ens_n3[1][1].size == 0
    assert len(diags_real) == 2

    # 4. Serial fallback path (freerun_cache_mode="off" forces run_serial_fallback).
    ch_a = selection_audio.build_selection_chart_for_onsets(
        onsets_a,
        audio_path="",
        bpm=120,
        beat_grid=grid,
        difficulty="challenge",
        meter=10,
        target_density=2.0,
        song_audio=None,
    )
    ch_empty = selection_audio.build_selection_chart_for_onsets(
        np.zeros(0, dtype=np.float64),
        audio_path="",
        bpm=120,
        beat_grid=grid,
        difficulty="beginner",
        meter=2,
        target_density=0.5,
        song_audio=None,
    )
    with sampling.step_logp_collector_scope() as lp_serial:
        res_ser = selection_eval.generate_charts_ensemble_autoregressive_batched(
            [(mdl, exp)],
            [[ch_a], [ch_empty]],
            [1.0],
            device=torch.device("cpu"),
            greedy=False,
            freerun_cache_mode="off",
            compile_step=False,
            seeds=[31, 32],
        )
    assert len(res_ser) == 2
    assert len(lp_serial) == 2
    assert lp_serial[0] is not None and -20.0 <= lp_serial[0].mean_step_logp <= 0.0
    assert lp_serial[1] is None

    # 5. Direct empty-chart non-compiled single ensemble call records None cleanly.
    with sampling.step_logp_collector_scope() as lp_empty_s:
        empty_res = selection_eval.generate_chart_ensemble_autoregressive(
            [(mdl, exp)],
            [ch_empty],
            [1.0],
            device=torch.device("cpu"),
            compile_step=False,
            freerun_cache_mode="off",
        )
    assert empty_res.size == 0
    assert lp_empty_s == [None]


def test_decode_pack_with_best_of_n_passthrough_validation_and_reranking() -> None:
    times = np.arange(20, dtype=np.float64) * 0.25
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 6.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    stair = np.asarray(
        [_code("1000"), _code("0100"), _code("0010"), _code("0001")] * 5,
        dtype=np.int64,
    )
    clean = np.asarray(
        [
            _code("1000"),
            _code("0001"),
            _code("0100"),
            _code("0010"),
            _code("1001"),
            _code("0100"),
            _code("0010"),
            _code("1000"),
            _code("0001"),
            _code("0110"),
        ]
        * 2,
        dtype=np.int64,
    )
    viol = clean.copy()
    viol[2] = _code("3000")

    def _fake_decode(chart_specs, **kwargs):
        seeds = kwargs.get("seeds") or [42 + i for i in range(len(chart_specs))]
        outer_lp = sampling.get_active_pack_logp_collector()
        if outer_lp is not None:
            outer_lp.clear()
            outer_lp.extend([None] * len(chart_specs))
        out = []
        for idx, (spec, sd) in enumerate(zip(chart_specs, seeds, strict=True)):
            t_arr = np.asarray(spec[0], dtype=np.float64)
            if t_arr.size == 0:
                out.append((np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)))
                continue
            rem = (int(sd) - 42) // 10007
            if rem == 0:
                out.append((t_arr, stair.copy()))
                lp = -0.80
            elif rem == 1:
                out.append((t_arr, clean.copy()))
                lp = -0.78
            else:
                out.append((t_arr, viol.copy()))
                lp = -0.20
            if outer_lp is not None:
                outer_lp[idx] = sampling.CandidateLogpStats(
                    mean_step_logp=lp,
                    mean_kind_logp=lp * 0.5,
                    mean_excess_logp=0.0,
                    kind_cal_l1=0.05,
                )
        return out

    specs = [
        (times, "challenge", 10, 2.0),
        (np.zeros(0, dtype=np.float64), "beginner", 2, 0.5),
    ]
    with mock.patch.object(
        pack_decode,
        "decode_pack_arrows_for_onsets",
        side_effect=_fake_decode,
        autospec=True,
    ) as spy:
        # N=1 passes straight through to baseline seed without expansion.
        out_n1 = musicality_rerank.decode_pack_with_best_of_n(
            specs,
            verifier_config=musicality_verifier.MusicalityVerifierConfig(best_of_n=1),
            arrow_model=None,
            audio_path="",
            bpm=120,
            beat_grid=grid,
            seeds=[42, 43],
        )
        assert spy.call_count == 1
        assert len(spy.call_args.args[0]) == 2
        np.testing.assert_array_equal(out_n1[0][1], stair)

        # Greedy passthrough skips N-candidate expansion even when best_of_n > 1.
        musicality_rerank.decode_pack_with_best_of_n(
            specs,
            verifier_config=musicality_verifier.MusicalityVerifierConfig(best_of_n=4),
            arrow_model=None,
            audio_path="",
            bpm=120,
            beat_grid=grid,
            selection_greedy=True,
            seeds=[42, 43],
        )
        assert spy.call_count == 2
        assert len(spy.call_args.args[0]) == 2

        # Mismatched seeds or optional sequence kwargs raise ValueError upfront (M4).
        with pytest.raises(ValueError, match="seeds length"):
            musicality_rerank.decode_pack_with_best_of_n(
                specs,
                verifier_config=musicality_verifier.MusicalityVerifierConfig(
                    best_of_n=3
                ),
                arrow_model=None,
                audio_path="",
                bpm=120,
                beat_grid=grid,
                seeds=[42],
            )
        with pytest.raises(ValueError, match="per_chart_decoding length"):
            musicality_rerank.decode_pack_with_best_of_n(
                specs,
                verifier_config=musicality_verifier.MusicalityVerifierConfig(
                    best_of_n=3
                ),
                arrow_model=None,
                audio_path="",
                bpm=120,
                beat_grid=grid,
                per_chart_decoding=[{"greedy": True}],
            )
        with pytest.raises(ValueError, match="stage2a_posteriors length"):
            musicality_rerank.decode_pack_with_best_of_n(
                specs,
                verifier_config=musicality_verifier.MusicalityVerifierConfig(
                    best_of_n=3
                ),
                arrow_model=None,
                audio_path="",
                bpm=120,
                beat_grid=grid,
                stage2a_posteriors=[np.zeros((20, 5), dtype=np.float32)],
            )

        # Multi-chart length reordering preserves exact seeds, results[orig_idx],
        # diag_buf order, and nested outer pack_logp_collector_scope (H1/L3/M5).
        short_t = times[:12]
        multi_specs = [
            (times[::-1].copy(), "challenge", 10, 2.0),
            (short_t.copy(), "hard", 8, 1.5),
        ]
        s2a_long = np.tile(
            np.array([-0.1, -3.0, -3.0, -3.0, -2.0], dtype=np.float32),
            (times.size, 1),
        )
        s2a_short = np.tile(
            np.array([-0.1, -3.0, -3.0, -3.0, -2.0], dtype=np.float32),
            (short_t.size, 1),
        )

        def _fake_decode_len(chart_specs, **kwargs):
            seeds_in = kwargs["seeds"]
            outer_lp = sampling.get_active_pack_logp_collector()
            if outer_lp is not None:
                outer_lp.clear()
                outer_lp.extend([None] * len(chart_specs))
            out = []
            for idx, (sp, sd) in enumerate(zip(chart_specs, seeds_in, strict=True)):
                t_arr = np.sort(np.asarray(sp[0], dtype=np.float64))
                rem = (int(sd) - (100 if t_arr.size == 20 else 200)) // 10007
                arr = (clean if rem == 1 else stair)[: t_arr.size].copy()
                out.append((t_arr, arr))
                if outer_lp is not None:
                    outer_lp[idx] = sampling.CandidateLogpStats(
                        -0.75 if rem == 1 else -0.80, -0.3, 0.0, 0.02
                    )
            return out

        spy.side_effect = _fake_decode_len
        with (
            sampling.pack_logp_collector_scope() as outer_lp_check,
            musicality_rerank.best_of_n_diagnostics_scope() as multi_diags,
        ):
            multi_out = musicality_rerank.decode_pack_with_best_of_n(
                multi_specs,
                verifier_config=musicality_verifier.MusicalityVerifierConfig(
                    best_of_n=2
                ),
                arrow_model=None,
                audio_path="",
                bpm=120,
                beat_grid=grid,
                stage2a_posteriors=[s2a_long[::-1].copy(), s2a_short],
                seeds=[100, 200],
            )
        # Shorter chart (seed 200, len 12) decoded first, longer chart (seed 100, len 20) second.
        assert spy.call_args.kwargs["seeds"] == [200, 200 + 10007, 100, 100 + 10007]
        assert multi_out[0][1].size == 20
        assert multi_out[1][1].size == 12
        np.testing.assert_array_equal(multi_out[0][1], clean)
        np.testing.assert_array_equal(multi_out[1][1], clean[:12])
        assert len(multi_diags) == 2
        assert len(outer_lp_check) == 2
        assert all(x is not None for x in outer_lp_check)
        spy.side_effect = _fake_decode

        # N=3 expands only the 1 non-empty chart into 3 candidates, rejects viol, picks clean!
        with musicality_rerank.best_of_n_diagnostics_scope() as diags:
            out_n3 = musicality_rerank.decode_pack_with_best_of_n(
                specs,
                verifier_config=musicality_verifier.MusicalityVerifierConfig(
                    best_of_n=3
                ),
                arrow_model=None,
                audio_path="",
                bpm=120,
                beat_grid=grid,
                beat_grids=[grid, grid],
                seeds=[42, 43],
            )
        assert spy.call_count == 4
        assert len(spy.call_args.args[0]) == 3
        assert len(spy.call_args.kwargs["beat_grids"]) == 3
        assert spy.call_args.kwargs["seeds"] == [42, 42 + 10007, 42 + 20014]
        np.testing.assert_array_equal(out_n3[0][1], clean)
        assert out_n3[1][1].size == 0
        assert len(diags) == 1
        assert diags[0].winner_idx == 1
        assert diags[0].guardrails_pass_count == 2
        assert diags[0].winner_score > diags[0].baseline_score
        summary = musicality_rerank.summarize_best_of_n_diagnostics(diags)
        assert summary["n_charts"] == 1
        assert summary["pct_changed_from_baseline"] == pytest.approx(100.0)
        assert summary["mean_delta_wandering"] < 0.0

        # Empty specs fast path.
        empty_out = musicality_rerank.decode_pack_with_best_of_n(
            [(np.zeros(0, dtype=np.float64), "beginner", 2, 0.5)],
            verifier_config=musicality_verifier.MusicalityVerifierConfig(best_of_n=4),
            arrow_model=None,
            audio_path="",
            bpm=120,
            beat_grid=grid,
        )
        assert empty_out[0][1].size == 0
    assert musicality_rerank.summarize_best_of_n_diagnostics([]) == {"n_charts": 0}

    # Helper edge branches: _beats_for_times (empty, grid=None bpm>0, bpm<=0), _expand_optional_seq(None),
    # CandidateLogpAccumulator with only blank code (valid_kind_count=0), and empty-ensemble step_logp scope.
    assert musicality_rerank._beats_for_times(np.zeros(0), grid, 120).size == 0  # type: ignore[union-attr]
    beats_bpm = musicality_rerank._beats_for_times(
        np.array([0.5, 1.0], dtype=np.float64), None, 120
    )
    assert beats_bpm is not None and np.allclose(beats_bpm, [1.0, 2.0])
    assert (
        musicality_rerank._beats_for_times(np.array([0.5], dtype=np.float64), None, 0)
        is None
    )
    assert musicality_rerank._expand_optional_seq(None, [0], 2) is None

    acc_blank = sampling.decode.StepLogpAccumulator()
    logits_invalid = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float64)
    acc_blank.update(logits_invalid, 0)
    fin_blank = acc_blank.finalize()
    assert fin_blank is not None and fin_blank.kind_cal_l1 == pytest.approx(0.0)

    mdl_e, exp_e = _build_tiny_itgpt_model()
    empty_chart = selection_audio.build_selection_chart_for_onsets(
        np.zeros(0, dtype=np.float64),
        audio_path="",
        bpm=120,
        beat_grid=grid,
        difficulty="beginner",
        meter=2,
        target_density=0.5,
        song_audio=None,
    )
    with sampling.step_logp_collector_scope() as empty_lp:
        ens_empty = selection_eval.generate_charts_ensemble_autoregressive_batched(
            [(mdl_e, exp_e)],
            [[empty_chart]],
            [1.0],
            device=torch.device("cpu"),
        )
    assert len(ens_empty) == 1 and ens_empty[0].size == 0 and empty_lp == [None]
