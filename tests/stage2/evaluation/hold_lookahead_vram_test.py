from __future__ import annotations

from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import (
    ensemble_generate,
    ensemble_generate_single,
    hold_lookahead_batched,
    hold_lookahead_biomech,
    hold_lookahead_state,
)


def _tiny_itgpt_exp() -> config.SelectionExperimentConfig:
    return config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=16,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            lstm_units=8,
            lstm_layers=1,
            d_model=16,
            n_heads=2,
            n_layers=1,
        ),
        run=config.SelectionRunConfig(),
    )


def _toy_chart(n_steps: int, seed: int) -> datasets.SelectionChart:
    rng = np.random.default_rng(seed)
    times = np.cumsum(rng.uniform(0.15, 0.30, size=n_steps))
    return datasets.SelectionChart(
        song_key=f"s_{seed}",
        difficulty="challenge",
        meter=10,
        bpm=136.0,
        density=4.0,
        times_sec=times,
        beats=times * 2.2,
        arrow_codes=np.zeros((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
        panel_recency=np.ones((n_steps, 4), dtype=np.float32),
    )


def test_slice_first_static_kv_and_mem_extraction_bit_exact() -> None:
    torch.manual_seed(0)
    k_buf = torch.randn((8, 2, 16, 4), dtype=torch.float32)
    v_buf = torch.randn((8, 2, 16, 4), dtype=torch.float32)
    idx_stream = torch.tensor([0, 0, 3, 3, 7, 7, 1, 2, 4, 5], dtype=torch.long)

    slot_cases = [
        # Contiguous pre-wraparound
        torch.tensor([0, 1, 2, 3, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]),
        # Single valid slot
        torch.tensor([-1, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]),
        # Wrapped circular buffer
        torch.tensor([10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        # Out-of-order span with contiguous index bounds [0..3]
        torch.tensor([0, 2, 1, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]),
    ]
    for max_cache_len in (None, 4):
        for sos in slot_cases:
            entry = {"k_buf": k_buf, "v_buf": v_buf, "step_of_slot": sos}
            got = hold_lookahead_state._extract_dynamic_kv_from_static(
                entry, idx_stream, max_cache_len=max_cache_len
            )
            assert got is not None
            valid_idx = torch.nonzero(sos >= 0, as_tuple=False).squeeze(-1)
            order = torch.argsort(sos.index_select(0, valid_idx))
            ordered_slots = valid_idx.index_select(0, order)
            if max_cache_len is not None and int(ordered_slots.numel()) > max_cache_len:
                ordered_slots = ordered_slots[-max_cache_len:]
            ref_k = k_buf.index_select(0, idx_stream).index_select(2, ordered_slots)
            ref_v = v_buf.index_select(0, idx_stream).index_select(2, ordered_slots)
            assert torch.equal(got[0], ref_k)
            assert torch.equal(got[1], ref_v)

    for has_null in (False, True):
        mem = {
            "static": True,
            "has_null_slot0": has_null,
            "prev_h": torch.randn((4, 8)),
            "prev_aud": torch.randn((4, 8)),
            "k_buf": torch.randn((4, 2, 12, 4)),
            "v_buf": torch.randn((4, 2, 12, 4)),
            "arrow_buf": torch.randint(0, 256, (4, 11)),
        }
        idx_b = torch.tensor([0, 0, 2, 3, 1, 1], dtype=torch.long)
        got_m = hold_lookahead_state._extract_dynamic_mem_state(mem, idx_b, step_idx=6)
        start = 1 if has_null else 0
        ref_k = mem["k_buf"].index_select(0, idx_b)[:, :, start : start + 6, :]
        ref_v = mem["v_buf"].index_select(0, idx_b)[:, :, start : start + 6, :]
        ref_a = mem["arrow_buf"].index_select(0, idx_b)[:, :6]
        assert torch.equal(got_m[2], ref_k)
        assert torch.equal(got_m[3], ref_v)
        assert torch.equal(got_m[4], ref_a)


def test_slot_plan_cache_dedups_syncs_and_fast_clone_rate_ctrl() -> None:
    from stepcovnet.stage2.evaluation import sampling

    torch.manual_seed(7)
    exp = _tiny_itgpt_exp()
    shared_sos = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.long)
    layers = [
        {
            "k_buf": torch.randn((4, 2, 8, 4)),
            "v_buf": torch.randn((4, 2, 8, 4)),
            "step_of_slot": shared_sos,
        }
        for _ in range(6)
    ]
    static_cache = {
        "static_cache": True,
        "attn_kv_caches": layers,
        "max_cache_len": 8,
    }
    real_nonzero = torch.nonzero
    calls = {"n": 0}

    def _counting_nonzero(*args: object, **kwargs: object) -> torch.Tensor:
        calls["n"] += 1
        return real_nonzero(*args, **kwargs)  # type: ignore[arg-type]

    with mock.patch.object(
        torch, "nonzero", side_effect=_counting_nonzero, autospec=True
    ):
        gathered = hold_lookahead_state.gather_freerun_cache(
            None,  # type: ignore[arg-type]
            exp,
            static_cache,
            [0, 2, 2],
            device=torch.device("cpu"),
            step_idx=4,
        )
    # All 6 layers share one step_of_slot tensor -> planned exactly once!
    assert calls["n"] == 1
    assert gathered["static_cache"] is False
    for idx, (k_out, v_out) in enumerate(gathered["attn_kv_caches"]):
        assert torch.equal(
            k_out,
            layers[idx]["k_buf"][:, :, :4, :].index_select(0, torch.tensor([0, 2, 2])),
        )
        assert torch.equal(
            v_out,
            layers[idx]["v_buf"][:, :, :4, :].index_select(0, torch.tensor([0, 2, 2])),
        )

    rc = sampling.NoteKindRateController.for_difficulty("challenge")
    rc.steps = 12
    rc.active_holds[1] = True
    rc.taps_while_held[2] = 3
    cloned = hold_lookahead_state.clone_rate_ctrl(rc)
    assert cloned is not None and cloned is not rc
    assert cloned.steps == 12
    assert np.array_equal(cloned.active_holds, rc.active_holds)
    assert np.array_equal(cloned.taps_while_held, rc.taps_while_held)
    cloned.active_holds[0] = True
    cloned.taps_while_held[2] = 9
    assert not bool(rc.active_holds[0])
    assert int(rc.taps_while_held[2]) == 3


def test_chunk_trig_specs_and_dynamic_vram_budget() -> None:
    specs = [(i, 4, 4, True, 0.0, None, None, None, None) for i in range(5)]
    chunks_8 = hold_lookahead_batched._chunk_trig_specs_by_beam_budget(specs, 8)
    assert [len(c) for c in chunks_8] == [1, 1, 1, 1, 1]
    chunks_16 = hold_lookahead_batched._chunk_trig_specs_by_beam_budget(specs, 16)
    assert [len(c) for c in chunks_16] == [2, 2, 1]
    chunks_0 = hold_lookahead_batched._chunk_trig_specs_by_beam_budget(specs, 0)
    assert [len(c) for c in chunks_0] == [5]
    # Single spec exceeding cap still makes progress in its own chunk.
    chunks_4 = hold_lookahead_batched._chunk_trig_specs_by_beam_budget(specs[:2], 4)
    assert [len(c) for c in chunks_4] == [1, 1]

    fake_cuda = torch.device("cuda", 0)
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "mem_get_info",
            return_value=(int(3.5 * 1024**3), int(8.0 * 1024**3)),
            autospec=True,
        ),
    ):
        assert (
            hold_lookahead_batched._resolve_max_active_beams(
                fake_cuda, step_idx=64, n_members=2
            )
            == 32
        )
        assert (
            hold_lookahead_batched._resolve_max_active_beams(
                fake_cuda, step_idx=1024, n_members=2
            )
            == 16
        )
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "mem_get_info",
            return_value=(int(1.4 * 1024**3), int(8.0 * 1024**3)),
            autospec=True,
        ),
    ):
        assert (
            hold_lookahead_batched._resolve_max_active_beams(
                fake_cuda, step_idx=1024, n_members=2
            )
            == 8
        )


def test_chunked_lookahead_matches_unchunked_and_single_bit_exact() -> None:
    torch.manual_seed(17)
    exp = _tiny_itgpt_exp()
    mdl = models.build_selection_model(exp).eval()
    charts = [_toy_chart(10, i) for i in range(4)]
    beam_cfg = hold_lookahead_biomech.LookaheadBeamConfig(
        beam_note_kind_temperature=0.9,
        trigger_kinds=True,
        diverse_kinds=True,
        biomech_weight=0.5,
    )
    dev = torch.device("cpu")
    with mock.patch.object(
        hold_lookahead_batched,
        "_resolve_max_active_beams",
        return_value=0,
        autospec=True,
    ):
        unchunked = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(mdl, exp)],
            [[c] for c in charts],
            [1.0],
            blend_mode="logits",
            device=dev,
            greedy=True,
            hold_lookahead=4,
            mbr_beam=4,
            mbr_use_marginal=True,
            beam_config=beam_cfg,
            compile_step=False,
        )
    with mock.patch.object(
        hold_lookahead_batched,
        "_resolve_max_active_beams",
        return_value=8,
        autospec=True,
    ):
        chunked = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(mdl, exp)],
            [[c] for c in charts],
            [1.0],
            blend_mode="logits",
            device=dev,
            greedy=True,
            hold_lookahead=4,
            mbr_beam=4,
            mbr_use_marginal=True,
            beam_config=beam_cfg,
            compile_step=False,
        )
    for i, ch in enumerate(charts):
        single = ensemble_generate_single.generate_chart_ensemble_autoregressive(
            [(mdl, exp)],
            [ch],
            [1.0],
            blend_mode="logits",
            device=dev,
            greedy=True,
            hold_lookahead=4,
            mbr_beam=4,
            mbr_use_marginal=True,
            beam_config=beam_cfg,
            compile_step=False,
        )
        np.testing.assert_array_equal(unchunked[i], chunked[i])
        np.testing.assert_array_equal(chunked[i], single)
