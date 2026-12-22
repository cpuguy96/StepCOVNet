from __future__ import annotations

import numpy as np
import pytest
import torch

from stepcovnet.core import hold_duration
from stepcovnet.e2e_eval import cli as e2e_cli
from stepcovnet.slot48 import dataset_cache
from stepcovnet.stage1 import datasets as itgpt_datasets
from stepcovnet.stage1.evaluation import grounding as itgpt_grounding
from stepcovnet.stage1.evaluation import predict as itgpt_predict
from stepcovnet.stage1.evaluation import slot48
from stepcovnet.stage1.models.families import conformer_families
from stepcovnet.stage2 import constants as sel_constants
from stepcovnet.stage2 import eval as sel_eval
from stepcovnet.stage2.evaluation import sampling
from stepcovnet.stage2.models.families import k4_itgpt_model


def test_hold_duration_buckets_and_loss() -> None:
    rows = ["2000", "0100", "3000", "2200", "0300", "3000", "1100"]
    codes = hold_duration.arrow_rows_to_codes(rows)
    beats = np.array([0.0, 0.5, 1.0, 2.0, 2.5, 5.0, 6.0], dtype=np.float64)
    targets = hold_duration.compute_hold_duration_targets_from_codes(codes, beats)
    assert targets[0] == hold_duration.encode_hold_duration_bucket(1.0)
    assert targets[1] == -100
    assert targets[2] == -100
    # Simultaneous hold at beat 2.0: min(0.5, 3.0) = 0.5 beats -> bucket 0
    assert targets[3] == hold_duration.encode_hold_duration_bucket(0.5)
    assert targets[-1] == -100

    short_probs = np.array([0.9, 0.1, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    long_probs = np.array([0, 0, 0, 0, 0, 0, 0.1, 0.9], dtype=np.float64)
    assert hold_duration.compute_hold_release_log_odds(
        short_probs, 1.0
    ) > hold_duration.compute_hold_release_log_odds(short_probs, 0.1)
    assert hold_duration.compute_hold_release_log_odds(
        short_probs, 1.0
    ) > hold_duration.compute_hold_release_log_odds(long_probs, 1.0)

    logits = torch.randn((2, 4, hold_duration.HOLD_DUR_NUM_BUCKETS), requires_grad=True)
    ignored = torch.full((2, 4), -100, dtype=torch.long)
    assert float(hold_duration.hold_duration_ce_loss(logits, ignored).item()) == 0.0
    tgt_t = torch.tensor([[-100, 0, -100, 3], [7, -100, -100, -100]], dtype=torch.long)
    loss = hold_duration.hold_duration_ce_loss(logits, tgt_t)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))


def test_hold_duration_edge_cases() -> None:
    assert hold_duration.arrow_rows_to_codes([]).shape == (0,)
    assert hold_duration.encode_hold_duration_bucket(0.0) == 0
    assert hold_duration.encode_hold_duration_bucket(float("nan")) == 0
    assert hold_duration.encode_hold_duration_bucket(10.0) == len(
        hold_duration.HOLD_DUR_EDGES_BEATS
    )
    # Empty / mismatched beats returns all -100; orphan hold end is ignored.
    assert np.all(
        hold_duration.compute_hold_duration_targets_from_codes(
            np.array([128], dtype=np.int64), np.array([], dtype=np.float64)
        )
        == -100
    )
    orphan = hold_duration.compute_hold_duration_targets_from_codes(
        np.array([192], dtype=np.int64), np.array([1.0], dtype=np.float64)
    )
    assert orphan.tolist() == [-100]
    # Wrong shape, zero sum, and elapsed past all bucket edges.
    assert hold_duration.compute_hold_release_log_odds(np.ones((2,)), 1.0) == 0.0
    assert (
        hold_duration.compute_hold_release_log_odds(
            np.zeros((hold_duration.HOLD_DUR_NUM_BUCKETS,)), 1.0
        )
        == 0.0
    )
    uniform = np.full((hold_duration.HOLD_DUR_NUM_BUCKETS,), 1.0 / 8.0)
    assert hold_duration.compute_hold_release_log_odds(uniform, 20.0) == pytest.approx(
        6.0
    )


def test_guard_cli_flags_and_sampling_release_bias() -> None:
    parser = e2e_cli._build_parser()
    defaults = parser.parse_args(["--training_index_paths", "idx.json"])
    assert defaults.selection_hold_chain_penalty == 3.0
    assert defaults.selection_streak_penalty == 1.5
    assert defaults.selection_hold_dur_decode_weight == 0.0

    custom = parser.parse_args(
        [
            "--training_index_paths",
            "idx.json",
            "--selection_hold_chain_penalty",
            "0.0",
            "--selection_streak_penalty",
            "0.0",
            "--selection_hold_dur_decode_weight",
            "0.75",
        ]
    )
    assert custom.selection_hold_chain_penalty == 0.0
    assert custom.selection_streak_penalty == 0.0
    assert custom.selection_hold_dur_decode_weight == 0.75

    sel_p = sel_eval._build_parser()
    sel_args = sel_p.parse_args(
        [
            "--config",
            "c.json",
            "--freerun_hold_chain_penalty",
            "0.0",
            "--freerun_streak_penalty",
            "0.0",
            "--freerun_hold_dur_decode_weight",
            "0.5",
        ]
    )
    assert sel_args.freerun_hold_chain_penalty == 0.0
    assert sel_args.freerun_streak_penalty == 0.0
    assert sel_args.freerun_hold_dur_decode_weight == 0.5

    # Streak penalty = 0 leaves repeated left taps unpenalized; 1.5 penalizes them
    raw = np.zeros((sel_constants.N_ARROW_CLASSES,), dtype=np.float32)
    history = [64, 64, 64, 64, 64]
    holding = np.zeros((4,), dtype=np.float32)
    unpen = sampling.score_step_logits(
        raw,
        generated=history,
        holding=holding,
        is_last_step=False,
        hold_start_bias=0.0,
        enforce_validity=False,
        repetition_penalty_base=1.0,
        streak_penalty=0.0,
    )
    pen = sampling.score_step_logits(
        raw,
        generated=history,
        holding=holding,
        is_last_step=False,
        hold_start_bias=0.0,
        enforce_validity=False,
        repetition_penalty_base=1.0,
        streak_penalty=1.5,
    )
    assert unpen[64] == 0.0
    assert pen[64] < -1.0

    # Hold duration release bias only affects actions releasing the held panel
    rel_logits = sampling.score_step_logits(
        raw,
        generated=[],
        holding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        is_last_step=False,
        hold_start_bias=0.0,
        enforce_validity=False,
        repetition_penalty_base=1.0,
        streak_penalty=0.0,
        hold_dur_release_bias=np.array([2.5, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    rel_code = 3 * 64  # '3000'
    keep_code = 0  # '0000'
    assert np.isclose(rel_logits[rel_code], 2.5)
    assert np.isclose(rel_logits[keep_code], 0.0)


def test_stage2_k4_itgpt_hold_dur_head_parity() -> None:
    torch.manual_seed(0)
    aux_dim = 18
    model = k4_itgpt_model.K4StreamItgptSelectionModel(
        aux_dim=aux_dim,
        audio_feature_type=sel_constants.AUDIO_TYPE_NONE,
        d_model=64,
        n_heads=4,
        stream_heads=2,
        n_pre_cross_layers=1,
        n_cross_layers=0,
        n_post_cross_layers=1,
        use_hold_duration_head=True,
    )
    model.eval()
    bsz, seq_len = 2, 5
    prev_tokens = torch.tensor(
        [
            [sel_constants.START_TOKEN_ID, 64, 16, 4, 1],
            [sel_constants.START_TOKEN_ID, 1, 4, 16, 64],
        ],
        dtype=torch.long,
    )
    aux = torch.randn((bsz, seq_len, aux_dim))
    out = model(prev_tokens, aux)
    assert "logits" in out and out["logits"].shape == (
        bsz,
        seq_len,
        sel_constants.N_ARROW_CLASSES,
    )
    assert "hold_dur_logits" in out
    assert out["hold_dur_logits"].shape == (
        bsz,
        seq_len,
        hold_duration.HOLD_DUR_NUM_BUCKETS,
    )

    cache = k4_itgpt_model.init_k4_itgpt_freerun_cache(model, aux)
    step_logits_all = []
    step_hdur_all = []
    for t in range(seq_len):
        step_out, cache = k4_itgpt_model.forward_k4_itgpt_step(
            model,
            prev_tokens[:, t : t + 1],
            aux[:, t : t + 1, :],
            cache,
            step_idx=t,
        )
        step_logits_all.append(step_out["logits"].squeeze(1))
        step_hdur_all.append(step_out["hold_dur_logits"].squeeze(1))
    cat_logits = torch.stack(step_logits_all, dim=1)
    cat_hdur = torch.stack(step_hdur_all, dim=1)
    assert torch.allclose(cat_logits, out["logits"], atol=1e-4)
    assert torch.allclose(cat_hdur, out["hold_dur_logits"], atol=1e-4)

    legacy_model = k4_itgpt_model.K4StreamItgptSelectionModel(
        aux_dim=14,
        audio_feature_type=sel_constants.AUDIO_TYPE_NONE,
        d_model=64,
        n_heads=4,
        stream_heads=2,
        n_pre_cross_layers=1,
        n_cross_layers=0,
        n_post_cross_layers=1,
        use_hold_duration_head=False,
    )
    assert legacy_model.hold_dur_head is None


def test_stage1_conformer_56ch_hold_dur_and_prefix_parity() -> None:
    torch.manual_seed(7)
    model = conformer_families.Stage1Conformer(
        d_model=64,
        n_heads=4,
        n_layers=1,
        d_skip=16,
        n_frames_per_beat=48,
        feature_dim=32,
        use_transient_stream=True,
        transient_dim=56,
        use_audio_context=False,
        hold_event_head=True,
        use_hold_duration_head=True,
    )
    model.eval()
    cfg = model.model_config()
    assert cfg["transient_dim"] == 56
    assert cfg["use_hold_duration_head"] is True

    bsz, n_beats = 2, 4
    audio = torch.randn((bsz, n_beats, 48, 32))
    transient = torch.randn((bsz, n_beats, 48, 56))
    bpm = torch.tensor([[140.0], [160.0]], dtype=torch.float32)
    diff = torch.tensor([[9.0], [11.0]], dtype=torch.float32)
    beat_mask = torch.ones((bsz, n_beats), dtype=torch.float32)

    full_inputs = {
        "audio": audio,
        "transient": transient,
        "bpm": bpm,
        "difficulty": diff,
        "beat_mask": beat_mask,
    }
    full_logits, full_aux = model.forward_with_aux(full_inputs)
    assert full_logits.shape == (bsz, n_beats, 48)
    assert full_aux is not None and "hold_dur_logits" in full_aux
    assert full_aux["hold_dur_logits"].shape == (bsz, n_beats, 48, 8)

    pref = model.encode_audio_prefix(
        {
            "audio": audio[:1],
            "transient": transient[:1],
            "beat_mask": beat_mask[:1],
        }
    )
    pref_logits, pref_aux = model.forward_from_audio_prefix(
        pref,
        bpm=bpm[:1],
        difficulty=diff[:1],
    )
    assert torch.allclose(pref_logits, full_logits[:1], atol=1e-4)
    assert pref_aux is not None
    assert torch.allclose(
        pref_aux["hold_dur_logits"], full_aux["hold_dur_logits"][:1], atol=1e-4
    )


def test_stage1_packing_and_auroc_diagnostics() -> None:
    chart = dataset_cache.DdclChart(
        song_key="pack/song",
        difficulty="hard",
        meter=9,
        beat_audio=np.ones((4, 48, 8), dtype=np.float32),
        stream=np.full((4, 2), 140.0, dtype=np.float32),
        slots=np.zeros((4, 48), dtype=np.float32),
        memlen=0,
        hold_start_slots=np.zeros((4, 48), dtype=np.float32),
        hold_end_slots=np.zeros((4, 48), dtype=np.float32),
        active_hold_slots=np.zeros((4, 48), dtype=np.float32),
        jump_slots=np.zeros((4, 48), dtype=np.float32),
        hold_dur_slots=np.full((4, 48), -100, dtype=np.int64),
    )
    chart.slots[0, 0] = 1.0
    chart.slots[0, 24] = 1.0
    chart.slots[1, 0] = 1.0
    chart.hold_start_slots[0, 0] = 1.0
    chart.active_hold_slots[0, 1:24] = 1.0
    chart.hold_end_slots[0, 24] = 1.0
    chart.jump_slots[1, 0] = 1.0
    chart.hold_dur_slots[0, 0] = 0

    packed_inputs, _, _ = itgpt_datasets.pack_charts_tensors(
        [chart],
        max_beats=64,
        include_hold_dur_targets=True,
    )
    assert int(packed_inputs["_hold_dur_targets"][0, 0, 0].item()) == 0

    hs_pred = np.full((4, 48), 0.05, dtype=np.float32)
    hs_pred[0, 0] = 0.9
    hs_pred[1, 0] = 0.3
    he_pred = np.full((4, 48), 0.05, dtype=np.float32)
    he_pred[0, 24] = 0.95
    hd_pred = np.zeros((4, 48, 8), dtype=np.float32)
    hd_pred[0, 0, 0] = 5.0
    metrics = slot48.score_hold_event_predictions(
        [hs_pred], [he_pred], [chart], hold_dur_preds=[hd_pred]
    )
    assert np.isclose(metrics["hold_start_auroc"], 1.0)
    assert np.isclose(metrics["hold_end_auroc"], 1.0)
    assert np.isclose(metrics["hold_end_active_auroc"], 1.0)
    assert np.isclose(metrics["jump_vs_hold_start_auroc"], 1.0)
    assert metrics["hold_prob_mean_on_hs"] > metrics["hold_prob_mean_on_jump"]
    assert np.isclose(metrics["hold_dur_top1_acc"], 1.0)


def test_evaluate_audio_grounding_streams_corrupted_charts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify grounding streams corrupted charts O(1) per chart when Aux decoding is active."""

    class _DummyModel(torch.nn.Module):
        pass

    charts = [
        dataset_cache.DdclChart(
            song_key=f"pack/song_{i}",
            difficulty="hard",
            meter=9,
            beat_audio=np.ones((4, 48, 8), dtype=np.float32),
            stream=np.full((4, 2), 140.0, dtype=np.float32),
            slots=np.zeros((4, 48), dtype=np.float32),
            memlen=0,
        )
        for i in range(3)
    ]
    charts[0].slots[0, 0] = 1.0
    charts[1].slots[1, 0] = 1.0
    charts[2].slots[2, 0] = 1.0

    batch_sizes: list[int] = []

    def _fake_predict(
        _model: object,
        batch_charts: list[dataset_cache.DdclChart],
        **_kwargs: object,
    ) -> tuple[list[np.ndarray], None, None]:
        batch_sizes.append(len(batch_charts))
        preds = [
            np.full(
                (c.n_beats, 48),
                0.9 if np.any(c.beat_audio != 0.0) else 0.0,
                dtype=np.float32,
            )
            for c in batch_charts
        ]
        return preds, None, None

    monkeypatch.setattr(itgpt_predict, "predict_charts_slots_and_holds", _fake_predict)
    none_preds = [np.asarray(c.slots, dtype=np.float32) for c in charts]
    report = itgpt_grounding.evaluate_audio_grounding(
        _DummyModel(),
        charts,
        none_predictions=none_preds,
        beat_vocab_blend_weight=0.1,
    )
    # 3 charts x 2 corrupted modes (shuffle, zeros) => 6 calls, each streaming 1 chart.
    assert batch_sizes == [1, 1, 1, 1, 1, 1]
    assert report.conditions["none"].slot_f1_at_05 == 1.0
    assert report.conditions["zeros"].slot_f1_at_05 == 0.0


def test_itgpt_pos_cache_survives_inference_mode_then_backward() -> None:
    """Verify validation under inference_mode does not poison eager train backward."""
    torch.manual_seed(0)
    aux_dim = 18
    model = k4_itgpt_model.K4StreamItgptSelectionModel(
        aux_dim=aux_dim,
        audio_feature_type=sel_constants.AUDIO_TYPE_MERT,
        d_model=32,
        n_heads=4,
        stream_heads=2,
        n_pre_cross_layers=1,
        n_cross_layers=1,
        n_post_cross_layers=1,
        mert_dim=8,
        use_biaudio_encoder=True,
        biaudio_layers=1,
        use_hold_duration_head=True,
    )
    prev_t = torch.zeros((2, 6), dtype=torch.long)
    aux_t = torch.randn((2, 6, aux_dim))
    aud_t = torch.randn((2, 6, 3, 8))

    model.eval()
    with torch.inference_mode():
        _ = model(prev_t, aux_t, step_audio=aud_t)

    model.train()
    out = model(prev_t, aux_t, step_audio=aud_t)
    loss = out["logits"].sum() + out["hold_dur_logits"].sum()
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
