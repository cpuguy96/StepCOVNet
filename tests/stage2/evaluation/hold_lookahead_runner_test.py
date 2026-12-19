from __future__ import annotations

from typing import Any
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import (
    ensemble_generate,
    hold_lookahead,
    hold_lookahead_cache_copy,
    hold_lookahead_runner,
    hold_lookahead_runner_pool,
    hold_lookahead_state,
)


def _tiny_exp(
    model_type: str,
    *,
    context_len: int = 4,
    use_causal_song_memory: bool = False,
) -> config.SelectionExperimentConfig:
    is_ddcl = model_type in constants.DDCL_MODEL_TYPES
    return config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=context_len,
            ddcl_audio_steps=2 if is_ddcl else 1,
        ),
        model=config.SelectionModelConfig(
            model_type=model_type,
            lstm_units=16 if is_ddcl else 8,
            lstm_layers=1,
            d_model=16,
            n_heads=2,
            n_layers=1,
            use_causal_song_memory=use_causal_song_memory,
        ),
        run=config.SelectionRunConfig(),
    )


def _init_pair(
    mdl: torch.nn.Module,
    mtype: str,
    aux_b: torch.Tensor,
    *,
    batch_size: int,
    n_steps: int,
    static_cache: bool,
) -> dict[str, Any]:
    cache_arg: Any = (
        batch_size
        if mtype
        in (
            constants.MODEL_TYPE_DDC,
            constants.MODEL_TYPE_DDCL,
            constants.MODEL_TYPE_K4_DDCL,
            constants.MODEL_TYPE_ITGPT,
        )
        else aux_b
    )
    c_kw: dict[str, Any] = {"max_steps": n_steps, "static_cache": static_cache}
    if mtype != constants.MODEL_TYPE_DDC:
        c_kw["max_cache_len"] = 4
    return mdl.init_freerun_cache(cache_arg, **c_kw)  # type: ignore[operator]


def _k4_idx(rows: list[int]) -> torch.Tensor:
    arr = np.asarray(rows, dtype=np.int64)
    return torch.from_numpy((arr[:, None] * 4 + np.arange(4)[None, :]).reshape(-1))


def test_resolve_lookahead_beam_bucket() -> None:
    assert hold_lookahead_runner.resolve_lookahead_beam_bucket(1) == 4
    assert hold_lookahead_runner.resolve_lookahead_beam_bucket(4) == 4
    assert hold_lookahead_runner.resolve_lookahead_beam_bucket(5) == 8
    assert hold_lookahead_runner.resolve_lookahead_beam_bucket(16) == 16
    assert hold_lookahead_runner.resolve_lookahead_beam_bucket(17) == 32
    assert hold_lookahead_runner.resolve_lookahead_beam_bucket(33) == 64
    assert hold_lookahead_runner.resolve_lookahead_beam_bucket(65) == 80


def test_copy_cache_into_static_all_families_dyn_and_static_parity() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(2027)
    b_src, n_steps, beam_cap = 2, 8, 8
    row_sel = [0, 1, 0, 1]
    idx_b = torch.tensor(row_sel, dtype=torch.long)
    idx_stream = _k4_idx(row_sel)
    specs = [(mt, False) for mt in constants.VALID_MODEL_TYPES] + [
        (constants.MODEL_TYPE_K4_ITGPT, True),
        (constants.MODEL_TYPE_K4_DDCL, True),
    ]
    for mtype, use_mem in specs:
        exp = _tiny_exp(mtype, context_len=4, use_causal_song_memory=use_mem)
        mdl = models.build_selection_model(exp).eval()
        is_k4 = mtype in constants.EXACT_K4_MODEL_TYPES
        aux_src = torch.randn((b_src, n_steps, exp.dataset.aux_dim))
        aux_cap = torch.zeros((beam_cap, n_steps, exp.dataset.aux_dim))
        dyn_c = _init_pair(
            mdl, mtype, aux_src, batch_size=b_src, n_steps=n_steps, static_cache=False
        )
        stat_src = _init_pair(
            mdl, mtype, aux_src, batch_size=b_src, n_steps=n_steps, static_cache=True
        )
        # Advance both past ring-buffer wraparound (steps 0..4).
        for t in range(5):
            tok_t = torch.full((b_src, 1), 1 + t, dtype=torch.long)
            aux_t = aux_src[:, t : t + 1, :]
            _, dyn_c = mdl.forward_step(tok_t, aux_t, dyn_c, step_idx=t)  # type: ignore[operator]
            _, stat_src = mdl.forward_step(tok_t, aux_t, stat_src, step_idx=t)  # type: ignore[operator]

        ref_dyn = hold_lookahead.gather_freerun_cache(
            mdl, exp, dyn_c, row_sel, device=dev, step_idx=4
        )
        dst_from_dyn = _init_pair(
            mdl, mtype, aux_cap, batch_size=beam_cap, n_steps=n_steps, static_cache=True
        )
        ok_dyn = hold_lookahead_cache_copy.copy_cache_into_static(
            dst_from_dyn,
            ref_dyn,
            batch_cap=beam_cap,
            n_beams=len(row_sel),
            step_idx=5,
        )
        assert ok_dyn, f"dyn->static copy failed for {mtype} (mem={use_mem})"

        dst_from_stat = _init_pair(
            mdl, mtype, aux_cap, batch_size=beam_cap, n_steps=n_steps, static_cache=True
        )
        ok_stat = hold_lookahead_cache_copy.copy_cache_into_static(
            dst_from_stat,
            stat_src,
            batch_cap=beam_cap,
            n_beams=len(row_sel),
            step_idx=5,
            row_indices_b=idx_b,
            row_indices_stream=idx_stream if is_k4 else None,
        )
        assert ok_stat, f"static->static copy failed for {mtype} (mem={use_mem})"

        # Rollout steps tau=5, 6 with padded trailing rows must match dynamic ref.
        for tau in (5, 6):
            beam_tok = torch.tensor([[1], [16], [64], [255]], dtype=torch.long)
            pad_tok = torch.full(
                (beam_cap, 1), constants.BLANK_TOKEN_ID, dtype=torch.long
            )
            pad_tok[: len(row_sel)] = beam_tok
            beam_aux = aux_src[row_sel, tau : tau + 1, :]
            pad_aux = torch.zeros((beam_cap, 1, exp.dataset.aux_dim))
            pad_aux[: len(row_sel)] = beam_aux
            ro_ref, ref_dyn = mdl.forward_step(
                beam_tok, beam_aux, ref_dyn, step_idx=tau
            )  # type: ignore[operator]
            ro_d, dst_from_dyn = mdl.forward_step(
                pad_tok, pad_aux, dst_from_dyn, step_idx=tau
            )  # type: ignore[operator]
            ro_s, dst_from_stat = mdl.forward_step(
                pad_tok, pad_aux, dst_from_stat, step_idx=tau
            )  # type: ignore[operator]
            torch.testing.assert_close(
                ro_d["logits"][: len(row_sel)],
                ro_ref["logits"],
                atol=1e-5,
                rtol=1e-5,
                msg=f"dyn->static mismatch for {mtype} (mem={use_mem}) tau={tau}",
            )
            torch.testing.assert_close(
                ro_s["logits"][: len(row_sel)],
                ro_ref["logits"],
                atol=1e-5,
                rtol=1e-5,
                msg=f"static->static mismatch for {mtype} (mem={use_mem}) tau={tau}",
            )

        # Main static source cache at step 5 must remain unpolluted.
        tok_5 = torch.full((b_src, 1), 6, dtype=torch.long)
        aux_5 = aux_src[:, 5:6, :]
        main_d, _ = mdl.forward_step(tok_5, aux_5, dyn_c, step_idx=5)  # type: ignore[operator]
        main_s, _ = mdl.forward_step(tok_5, aux_5, stat_src, step_idx=5)  # type: ignore[operator]
        torch.testing.assert_close(
            main_s["logits"], main_d["logits"], atol=1e-5, rtol=1e-5
        )


def test_gather_static_cache_rows_in_place_dup_shrink_identity() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(11)
    n_steps, beam_cap = 8, 8
    specs = [
        (constants.MODEL_TYPE_K4_ITGPT, True),
        (constants.MODEL_TYPE_K4_DDCL, True),
        (constants.MODEL_TYPE_ITGPT, True),
        (constants.MODEL_TYPE_K4_GLA, False),
    ]
    for mtype, use_mem in specs:
        exp = _tiny_exp(mtype, context_len=4, use_causal_song_memory=use_mem)
        mdl = models.build_selection_model(exp).eval()
        aux = torch.randn((beam_cap, n_steps, exp.dataset.aux_dim))
        sc = _init_pair(
            mdl, mtype, aux, batch_size=beam_cap, n_steps=n_steps, static_cache=True
        )
        dc = _init_pair(
            mdl, mtype, aux, batch_size=beam_cap, n_steps=n_steps, static_cache=False
        )
        for t in range(5):
            tok_t = torch.arange(beam_cap, dtype=torch.long).view(beam_cap, 1) + t
            aux_t = aux[:, t : t + 1, :]
            _, sc = mdl.forward_step(tok_t, aux_t, sc, step_idx=t)  # type: ignore[operator]
            _, dc = mdl.forward_step(tok_t, aux_t, dc, step_idx=t)  # type: ignore[operator]

        # Identity no-op.
        assert hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
            sc, list(range(4)), batch_cap=beam_cap, n_prev=4, device=dev
        )
        # Duplicate + reorder + shrink: [2, 2, 0, 3].
        perm = [2, 2, 0, 3]
        assert hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
            sc, perm, batch_cap=beam_cap, n_prev=4, device=dev
        )
        dc_g = hold_lookahead_state.gather_freerun_cache(
            mdl, exp, dc, perm, device=dev, step_idx=5
        )
        tok_5 = torch.tensor([[10], [20], [30], [40]], dtype=torch.long)
        pad_tok = torch.full((beam_cap, 1), constants.BLANK_TOKEN_ID, dtype=torch.long)
        pad_tok[:4] = tok_5
        aux_5 = aux[perm, 5:6, :]
        pad_aux = torch.zeros((beam_cap, 1, exp.dataset.aux_dim))
        pad_aux[:4] = aux_5
        out_s, _ = mdl.forward_step(pad_tok, pad_aux, sc, step_idx=5)  # type: ignore[operator]
        out_d, _ = mdl.forward_step(tok_5, aux_5, dc_g, step_idx=5)  # type: ignore[operator]
        torch.testing.assert_close(
            out_s["logits"][:4], out_d["logits"], atol=1e-5, rtol=1e-5
        )


def test_copy_cache_graceful_fallback_on_mismatch_and_cpu_runner() -> None:
    # Mismatched pos_offset or max_cache_len or n_beams > batch_cap returns False cleanly.
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4},
        {"pos_offset": 1, "max_cache_len": 4},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4},
        {"pos_offset": 0, "max_cache_len": 8},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4},
        {"pos_offset": 0, "max_cache_len": 4},
        batch_cap=4,
        n_beams=5,
        step_idx=2,
    )
    # CPU runner lookup always returns None (graceful fallback).
    assert (
        hold_lookahead_runner_pool.get_or_create_lookahead_runner(
            {},
            {},
            n_beams=4,
            bucket_len=16,
            device=torch.device("cpu"),
            amp_dtype=None,
            act_dtype=torch.float32,
        )
        is None
    )
    # Stub module missing init_freerun_cache returns None even when CUDA is mocked on.
    with mock.patch.object(torch.cuda, "is_available", return_value=True):
        assert (
            hold_lookahead_runner_pool.get_or_create_lookahead_runner(
                {"model": torch.nn.Linear(2, 2)},
                {},
                n_beams=4,
                bucket_len=16,
                device=torch.device("cuda", 0),
                amp_dtype=None,
                act_dtype=torch.float32,
            )
            is None
        )


def test_batched_lookahead_end_to_end_cpu_and_optional_cuda_graph() -> None:
    ch = datasets.SelectionChart(
        song_key="lr_e2e",
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 1.4, 8, dtype=np.float64),
        beats=np.linspace(0.0, 3.5, 8, dtype=np.float64),
        arrow_codes=np.full((8,), 1, dtype=np.int64),
        delta_beat_prev=np.full((8,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((8,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((8,), dtype=np.float32),
        hold_states=np.zeros((8, 4), dtype=np.float32),
        audio_path="",
    )
    torch.manual_seed(314)
    fams = (constants.MODEL_TYPE_K4_ITGPT, constants.MODEL_TYPE_K4_DDCL)
    exps = [_tiny_exp(mt, context_len=4) for mt in fams]
    mdls = [models.build_selection_model(e).eval() for e in exps]
    members = list(zip(mdls, exps, strict=True))
    kw: dict[str, Any] = {
        "greedy": True,
        "precision": "fp32",
        "hold_lookahead": 2,
        "mbr_beam": 4,
        "hold_lookahead_margin": 5.0,
        "hold_lookahead_top_m": 1,
    }
    cpu_out = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
        members,
        [[ch, ch]],
        [0.6, 0.4],
        device=torch.device("cpu"),
        compile_step=False,
        **kw,
    )
    assert len(cpu_out) == 1 and cpu_out[0].shape == (8,)

    if torch.cuda.is_available():
        cuda = torch.device("cuda")
        c_members = [(m.to(cuda).eval(), e) for m, e in members]
        hold_lookahead_runner_pool.evict_lookahead_runners(device=cuda)
        try:
            ref_cuda = (
                ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                    c_members,
                    [[ch, ch]],
                    [0.6, 0.4],
                    device=cuda,
                    compile_step=False,
                    **kw,
                )
            )
            stats_before = hold_lookahead_runner.get_lookahead_step_runner_stats()
            cg_cuda = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                c_members, [[ch, ch]], [0.6, 0.4], device=cuda, compile_step=True, **kw
            )
            stats_after = hold_lookahead_runner.get_lookahead_step_runner_stats()
            assert stats_after["captures"] > stats_before["captures"]
            assert stats_after["replays"] > stats_before["replays"]
            np.testing.assert_array_equal(cg_cuda[0], ref_cuda[0])
        finally:
            hold_lookahead_runner_pool.evict_lookahead_runners(device=cuda)
