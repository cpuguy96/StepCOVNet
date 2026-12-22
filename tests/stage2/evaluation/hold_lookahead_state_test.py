from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.evaluation import hold_lookahead_state as hls
from stepcovnet.stage2.evaluation import sampling


def test_gather_tensor_or_nested_and_kv_slot_planning() -> None:
    idx = torch.tensor([0, 1], dtype=torch.long)
    # scalar tensor, list, dict, non-tensor
    scalar_t = torch.tensor(3)
    assert hls._gather_tensor_or_nested(scalar_t, idx) is scalar_t
    assert hls._gather_tensor_or_nested("x", idx) == "x"
    assert hls._gather_tensor_or_nested([torch.zeros((2, 3)), None], idx)[0].shape == (
        2,
        3,
    )
    assert hls._gather_tensor_or_nested({"a": torch.zeros((2, 3))}, idx)["a"].shape == (
        2,
        3,
    )
    assert hls._gather_tensor_or_nested((torch.zeros((2, 3)),), idx)[0].shape == (2, 3)

    # _plan_static_kv_slots empty & cached hit & max_cache_len truncation & non-contiguous
    cache_map: dict[
        tuple[int, int, int | None], tuple[torch.Tensor | None, int | None, int]
    ] = {}
    empty_sos = torch.full((4,), -1, dtype=torch.long)
    assert hls._plan_static_kv_slots(empty_sos, 2, cache_map) == (None, None, 0)
    assert hls._plan_static_kv_slots(empty_sos, 2, cache_map) == (None, None, 0)
    wrap_sos = torch.tensor([2, 3, 0, 1], dtype=torch.long)
    plan_w = hls._plan_static_kv_slots(wrap_sos, 2, cache_map)
    assert plan_w[2] == 2

    # _extract_dynamic_kv_from_static: None, dynamic tuple, shared_step_of_slot fallback, empty, contiguous, both index orders
    assert hls._extract_dynamic_kv_from_static(None, idx) is None
    dyn_pair = (torch.zeros((2, 1, 2, 2)), torch.zeros((2, 1, 2, 2)))
    assert hls._extract_dynamic_kv_from_static(dyn_pair, idx)[0].shape == (2, 1, 2, 2)  # type: ignore[index]
    ent_empty = {
        "k_buf": torch.zeros((2, 1, 4, 2)),
        "v_buf": torch.zeros((2, 1, 4, 2)),
        "step_of_slot": torch.full((4,), -1, dtype=torch.long),
    }
    assert hls._extract_dynamic_kv_from_static(ent_empty, idx) is None
    shared_sos = torch.tensor([0, 1, -1, -1], dtype=torch.long)
    got_sh = hls._extract_dynamic_kv_from_static(
        ent_empty, idx, shared_step_of_slot=shared_sos
    )
    assert got_sh is not None and got_sh[0].shape == (2, 1, 2, 2)
    ent_wrap = {
        "k": torch.zeros((4, 1, 4, 2)),
        "v": torch.zeros((4, 1, 4, 2)),
        "step_of_slot": torch.tensor([3, 4, 1, 2], dtype=torch.long),
    }
    assert (
        hls._extract_dynamic_kv_from_static(
            ent_wrap, torch.tensor([0]), max_cache_len=3
        )
        is not None
    )
    assert (
        hls._extract_dynamic_kv_from_static(
            ent_wrap, torch.tensor([0, 1, 2, 3, 0, 1]), max_cache_len=3
        )
        is not None
    )

    # _extract_dynamic_layer_state & _find_shared_step_of_slot
    assert hls._extract_dynamic_layer_state({"other": 1}, idx) == {"other": 1}
    assert hls._extract_dynamic_layer_state("raw", idx) == "raw"
    assert hls._extract_dynamic_layer_state(
        {"state": torch.zeros((2, 2))}, idx
    ).shape == (2, 2)
    assert (
        hls._find_shared_step_of_slot(
            {
                "layer_states": [
                    "bad",
                    {"step_of_slot": "not_tensor"},
                    {"step_of_slot": empty_sos},
                    {"step_of_slot": shared_sos},
                ]
            }
        )
        is shared_sos
    )
    assert hls._find_shared_step_of_slot({"layer_states": [None]}) is None

    # _extract_dynamic_mem_state: None, dynamic tuple, static missing step_idx raises
    assert hls._extract_dynamic_mem_state(None, idx, step_idx=0) is None
    assert hls._extract_dynamic_mem_state((torch.zeros((2, 2)),), idx, step_idx=0)[
        0
    ].shape == (2, 2)
    with pytest.raises(ValueError, match="step_idx is required"):
        hls._extract_dynamic_mem_state({"static": True}, idx, step_idx=None)


def test_score_clone_surrogate_and_gather_beam_caches_edges() -> None:
    # score_chart_step_logprobs with rate_ctrl + non-1 note_kind_temperature + raw_out
    rc = sampling.NoteKindRateController(
        hold_min=0.05, hold_max=0.2, jump_min=0.05, jump_max=0.2, s1_hold_rc_gate=0.5
    )
    ch = types.SimpleNamespace(
        delta_beat_next=np.array([0.5, 0.5]),
        beats=np.array([0.0, 0.5]),
        times_sec=np.array([0.0, 0.25]),
        s1_hold_start_probs=np.array([0.6, 0.6], dtype=np.float32),
        s1_hold_end_probs=None,
        s1_jump_probs=None,
    )
    raw_out: list[np.ndarray] = []
    lp, leg = hls.score_chart_step_logprobs(
        np.zeros(constants.N_ARROW_CLASSES, dtype=np.float32),
        chart=ch,
        t_idx=1,
        n_steps=2,
        generated=[64],
        holding=np.zeros(4, dtype=np.float32),
        foot_state=hls.hold_state.FootStanceState(),
        rate_ctrl=rc,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.0,
        hold_chain_penalty=0.0,
        crossover_penalty=0.0,
        doublestep_penalty=0.0,
        s1_hold_prior_alpha=0.0,
        s1_hold_prior_center=0.5,
        note_kind_temperature=0.7,
        raw_out=raw_out,
    )
    assert lp.shape == (256,) and leg.shape == (256,) and len(raw_out) == 1

    # clone_rate_ctrl subclass uses deepcopy
    class _SubRC(sampling.NoteKindRateController):
        pass

    sub = _SubRC(hold_min=0.0, hold_max=1.0, jump_min=0.0, jump_max=1.0)
    assert isinstance(hls.clone_rate_ctrl(sub), _SubRC)

    # validate_hold_lookahead_top_m & select_lookahead_surrogate_members errors & zero-sum weights
    with pytest.raises(ValueError):
        hls.validate_hold_lookahead_top_m(-1)
    with pytest.raises(ValueError):
        hls.select_lookahead_surrogate_members([], 1)
    chosen, w_norm = hls.select_lookahead_surrogate_members([0.0, 0.0, 0.0], 2)
    assert len(chosen) == 2 and w_norm == (0.5, 0.5)

    # gather_beam_caches_and_meta with len(caches) != len(member_indices)
    ds = config.SelectionDatasetConfig(training_index_path="idx.json")
    exp = config.SelectionExperimentConfig(
        dataset=ds,
        model=config.SelectionModelConfig(model_type=constants.MODEL_TYPE_ITGPT),
        run=config.SelectionRunConfig(),
    )
    mp = {"model": torch.nn.Identity(), "exp": exp}
    cs, mh = hls.gather_beam_caches_and_meta(
        [mp, mp],
        [{"a": torch.zeros((2, 1))}, {"a": torch.zeros((2, 1))}],
        None,
        [0, 1],
        device=torch.device("cpu"),
        member_indices=[1],
    )
    assert len(cs) == 1 and mh is None

    # advance_beam_step_state with rate_ctrl
    _, _, _, _, rc_out = hls.advance_beam_step_state(
        np.zeros(4, dtype=np.float32),
        np.zeros(4, dtype=np.float64),
        np.zeros(4, dtype=bool),
        hls.hold_state.FootStanceState(),
        rc,
        action=64,
        beat=0.0,
        time_sec=0.0,
    )
    assert rc_out is not None
    # Additional edges: _find_shared_step_of_slot empty list, score_chart_step_logprobs raw_out with T_nk=1 (611),
    # gather_beam_caches_and_meta with meta_hidden=None & len(caches)==len(member_indices) (684)
    raw_t1: list[np.ndarray] = []
    hls.score_chart_step_logprobs(
        np.zeros(constants.N_ARROW_CLASSES, dtype=np.float32),
        chart=ch,
        t_idx=0,
        n_steps=2,
        generated=[],
        holding=np.zeros(4, dtype=np.float32),
        foot_state=hls.hold_state.FootStanceState(),
        rate_ctrl=None,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.0,
        hold_chain_penalty=0.0,
        crossover_penalty=0.0,
        doublestep_penalty=0.0,
        s1_hold_prior_alpha=0.0,
        s1_hold_prior_center=0.5,
        note_kind_temperature=1.0,
        raw_out=raw_t1,
    )
    assert len(raw_t1) == 1
    assert hls.select_lookahead_surrogate_members([0.2, 0.3, 0.8], 2) == (
        (1, 2),
        (0.3 / 1.1, 0.8 / 1.1),
    )
    cs2, _ = hls.gather_beam_caches_and_meta(
        [mp, mp],
        [{"a": torch.zeros((2, 1))}],
        None,
        [0, 1],
        device=torch.device("cpu"),
        member_indices=[1],
    )
    assert len(cs2) == 1
