from __future__ import annotations

import types
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import config, constants, hold_state, motif
from stepcovnet.stage2.evaluation import (
    hold_lookahead_beam_step as bstep,
)
from stepcovnet.stage2.evaluation import (
    hold_lookahead_runner as runner_mod,
)
from stepcovnet.stage2.evaluation import (
    hold_lookahead_runner_pool as pool_mod,
)


def test_step_batched_beam_ensemble_logits_v3_meta_and_simulated_cuda_runners() -> None:
    dev = torch.device("cpu")
    ds = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        context_len=6,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_foot_stance_input=True,
        use_motif_input=True,
        motif_version=3,
        motif_top_k=1,
    )
    mc = config.SelectionModelConfig(model_type=constants.MODEL_TYPE_ITGPT)
    exp = config.SelectionExperimentConfig(
        dataset=ds, model=mc, run=config.SelectionRunConfig()
    )

    class _FakeModel(torch.nn.Module):
        def forward_step(
            self,
            tok: torch.Tensor,
            _aux: torch.Tensor,
            cache: dict[str, object],
            **_kw: object,
        ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
            return {"logits": torch.zeros((tok.shape[0], 1, 256))}, cache

    m_idx = motif.CausalMotifIndex(
        match_idx=np.array([-1, 0], dtype=np.int64),
        match_sim=np.array([0.0, 0.9], dtype=np.float32),
        match_beat_lag=np.zeros((2,), dtype=np.float32),
        cand_idx=np.array([[-1], [0]], dtype=np.int64),
        cand_sim=np.array([[0.0], [0.9]], dtype=np.float32),
        cand_beat_lag=np.zeros((2, 1), dtype=np.float32),
    )
    mdl = _FakeModel()
    prep = types.SimpleNamespace(
        member_prepared=[{"model": mdl, "exp": exp, "ds": ds, "mc": mc}],
        member_aux_gidx=[0],
        member_v3_gidx=[0],
        aux_groups=[
            {
                "aux_step_np": np.zeros((1, 1, ds.aux_dim), dtype=np.float32),
                "aux_bases_b": [np.zeros((2, ds.aux_dim), dtype=np.float32)],
                "hold_sl": ds.hold_state_slice,
                "rec_sl": ds.panel_recency_slice,
                "mot_sl": ds.motif_slice,
                "foot_sl": ds.foot_stance_slice,
                "motif_idxs": [m_idx],
                "motif_min_sim": 0.5,
                "motif_version": 3,
            }
        ],
        v3_groups=[
            {
                "cf_np": np.zeros(
                    (1, 1, 1, config.effective_motif_v3_cand_dim(ds, mc)),
                    dtype=np.float32,
                ),
                "motif_idxs": [m_idx],
                "motif_min_sim": 0.5,
                "use_prev_cont": False,
                "use_rhythm_context": False,
            }
        ],
        beats_pad=np.array([[0.0, 0.5]], dtype=np.float64),
        times_pad=np.array([[0.0, 0.25]], dtype=np.float64),
        n_steps_arr=np.array([2], dtype=np.int64),
        ref_charts=[types.SimpleNamespace(beats=np.array([0.0, 0.5]))],
        cpu_tail_np=np.zeros((1, 12), dtype=np.float32),
        db_prev_norm_pad=np.zeros((1, 2), dtype=np.float32),
        db_next_norm_pad=np.zeros((1, 2), dtype=np.float32),
        db_prev_pad=np.zeros((1, 2), dtype=np.float32),
        db_next_pad=np.zeros((1, 2), dtype=np.float32),
        diff_onehot=np.zeros((1, 5), dtype=np.float32),
        act_dtype=torch.float32,
        amp_dtype=None,
        compile_step=True,
        compile_step_inductor=False,
        bucket_len=4,
    )

    from stepcovnet.stacking import meta_stacker as ms_mod

    ms_net = ms_mod.CausalEnsembleMetaStacker(n_models=1).eval()

    # 1) CPU path with motif_v3 + meta_stacker + member_indices
    lg_out, leg_out, cr_out, nxt_c, nxt_mh = bstep.step_batched_beam_ensemble_logits(
        prep,  # type: ignore[arg-type]
        1,
        beam_orig_b=[0],
        beam_prev_tok=[64],
        beam_gen=[[64]],
        beam_consec_du=[[0]],
        beam_holding=[np.zeros(4, dtype=np.float32)],
        beam_last_active=[np.zeros(4, dtype=np.float64)],
        beam_has_active=[np.zeros(4, dtype=bool)],
        beam_foot=[hold_state.FootStanceState()],
        beam_caches=[{"c": 1}],
        beam_meta_hidden=None,
        weights=[1.0],
        weights_t=torch.tensor([[[1.0]]]),
        blend_mode="probs",
        meta_stacker=ms_net,
        device=dev,
        need_crossed_mask=True,
        member_indices=[0],
    )
    assert (
        lg_out.shape == (1, 256)
        and leg_out.shape == (1, 256)
        and cr_out.shape == (1, 256)
    )
    assert len(nxt_c) == 1 and nxt_mh is not None

    # 2) Simulated CUDA runner: success (with active_runners & without), load_ok=False, run_step raises (owned & unowned)
    fake_cuda = types.SimpleNamespace(type="cuda", index=0)

    class _FakeRunner:
        def __init__(self, load_ok: bool = True, fail_run: bool = False) -> None:
            self.cache: dict[str, object] = {"r": 1}
            self.load_ok = load_ok
            self.fail_run = fail_run

        def load_from_cache(self, *_a: object, **_kw: object) -> bool:
            return self.load_ok

        def run_step(self, *_a: object, **_kw: object) -> torch.Tensor:
            if self.fail_run:
                raise RuntimeError("runner boom")
            return torch.zeros((1, 256))

    orig_to = torch.Tensor.to
    orig_empty = torch.empty
    orig_from_numpy = torch.from_numpy
    with (
        mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
        mock.patch(
            "torch.empty",
            lambda shape, **kw: orig_empty(shape, dtype=kw.get("dtype")),
        ),
        mock.patch.object(
            torch.Tensor,
            "to",
            lambda self, *a, **kw: orig_to(self, torch.device("cpu")),
        ),
        mock.patch.object(
            pool_mod, "evict_single_lookahead_runner", return_value=True, autospec=True
        ),
        mock.patch(
            "stepcovnet.stage2.evaluation.hold_lookahead_state.gather_freerun_cache",
            return_value={"dyn": 1},
            autospec=True,
        ),
    ):
        # Unowned runner succeeds with non-None active_runners (covers 205-206)
        act_ok: list[object] = [None]
        r_ok_slot = _FakeRunner()
        with mock.patch.object(
            pool_mod,
            "get_or_create_lookahead_runner",
            return_value=r_ok_slot,
            autospec=True,
        ):
            _, _, _, nc_slot, _ = bstep.step_batched_beam_ensemble_logits(
                prep,  # type: ignore[arg-type]
                1,
                beam_orig_b=[0],
                beam_prev_tok=[64],
                beam_gen=[[64]],
                beam_consec_du=[[0]],
                beam_holding=[np.zeros(4, dtype=np.float32)],
                beam_last_active=[np.zeros(4, dtype=np.float64)],
                beam_has_active=[np.zeros(4, dtype=bool)],
                beam_foot=[hold_state.FootStanceState()],
                beam_caches=[{"c": 1}],
                beam_meta_hidden=None,
                weights=[1.0],
                weights_t=torch.tensor([[[1.0]]]),
                blend_mode="probs",
                meta_stacker=None,
                device=fake_cuda,  # type: ignore[arg-type]
                need_crossed_mask=False,
                active_runners=act_ok,  # type: ignore[arg-type]
            )
            assert act_ok[0] is r_ok_slot and nc_slot[0] is r_ok_slot.cache
        # Unowned runner succeeds -> copies dynamic cache via gather_freerun_cache
        with mock.patch.object(
            pool_mod,
            "get_or_create_lookahead_runner",
            return_value=_FakeRunner(),
            autospec=True,
        ):
            _, _, _, nc_u, _ = bstep.step_batched_beam_ensemble_logits(
                prep,  # type: ignore[arg-type]
                1,
                beam_orig_b=[0],
                beam_prev_tok=[64],
                beam_gen=[[64]],
                beam_consec_du=[[0]],
                beam_holding=[np.zeros(4, dtype=np.float32)],
                beam_last_active=[np.zeros(4, dtype=np.float64)],
                beam_has_active=[np.zeros(4, dtype=bool)],
                beam_foot=[hold_state.FootStanceState()],
                beam_caches=[{"c": 1}],
                beam_meta_hidden=None,
                weights=[1.0],
                weights_t=torch.tensor([[[1.0]]]),
                blend_mode="probs",
                meta_stacker=None,
                device=fake_cuda,  # type: ignore[arg-type]
                need_crossed_mask=False,
                active_runners=None,
            )
            assert nc_u == [{"dyn": 1}]
        # Unowned runner fails when active_runners=None (covers 224->226)
        with mock.patch.object(
            pool_mod,
            "get_or_create_lookahead_runner",
            return_value=_FakeRunner(fail_run=True),
            autospec=True,
        ):
            bstep.step_batched_beam_ensemble_logits(
                prep,  # type: ignore[arg-type]
                1,
                beam_orig_b=[0],
                beam_prev_tok=[64],
                beam_gen=[[64]],
                beam_consec_du=[[0]],
                beam_holding=[np.zeros(4, dtype=np.float32)],
                beam_last_active=[np.zeros(4, dtype=np.float64)],
                beam_has_active=[np.zeros(4, dtype=bool)],
                beam_foot=[hold_state.FootStanceState()],
                beam_caches=[{"c": 1}],
                beam_meta_hidden=None,
                weights=[1.0],
                weights_t=torch.tensor([[[1.0]]]),
                blend_mode="probs",
                meta_stacker=None,
                device=fake_cuda,  # type: ignore[arg-type]
                need_crossed_mask=False,
                active_runners=None,
            )
        # get_or_create_lookahead_runner returns None (covers 186->189, 189->233)
        with mock.patch.object(
            pool_mod,
            "get_or_create_lookahead_runner",
            return_value=None,
            autospec=True,
        ):
            bstep.step_batched_beam_ensemble_logits(
                prep,  # type: ignore[arg-type]
                1,
                beam_orig_b=[0],
                beam_prev_tok=[64],
                beam_gen=[[64]],
                beam_consec_du=[[0]],
                beam_holding=[np.zeros(4, dtype=np.float32)],
                beam_last_active=[np.zeros(4, dtype=np.float64)],
                beam_has_active=[np.zeros(4, dtype=bool)],
                beam_foot=[hold_state.FootStanceState()],
                beam_caches=[{"c": 1}],
                beam_meta_hidden=None,
                weights=[1.0],
                weights_t=torch.tensor([[[1.0]]]),
                blend_mode="probs",
                meta_stacker=None,
                device=fake_cuda,  # type: ignore[arg-type]
                need_crossed_mask=False,
                active_runners=None,
            )
        # load_ok=False when active_runners=None (covers 231->233)
        with mock.patch.object(
            pool_mod,
            "get_or_create_lookahead_runner",
            return_value=_FakeRunner(load_ok=False),
            autospec=True,
        ):
            bstep.step_batched_beam_ensemble_logits(
                prep,  # type: ignore[arg-type]
                1,
                beam_orig_b=[0],
                beam_prev_tok=[64],
                beam_gen=[[64]],
                beam_consec_du=[[0]],
                beam_holding=[np.zeros(4, dtype=np.float32)],
                beam_last_active=[np.zeros(4, dtype=np.float64)],
                beam_has_active=[np.zeros(4, dtype=bool)],
                beam_foot=[hold_state.FootStanceState()],
                beam_caches=[{"c": 1}],
                beam_meta_hidden=None,
                weights=[1.0],
                weights_t=torch.tensor([[[1.0]]]),
                blend_mode="probs",
                meta_stacker=None,
                device=fake_cuda,  # type: ignore[arg-type]
                need_crossed_mask=False,
                active_runners=None,
            )
        # Active group with motif_idxs=[None] (covers 99->107) and unused extra group (75)
        prep_extra = types.SimpleNamespace(
            **{
                **prep.__dict__,
                "aux_groups": [
                    {**prep.aux_groups[0], "motif_idxs": [None]},
                    {**prep.aux_groups[0], "motif_idxs": [None]},
                ],
                "v3_groups": [
                    {**prep.v3_groups[0], "motif_idxs": [None]},
                ],
            }
        )
        bstep.step_batched_beam_ensemble_logits(
            prep_extra,  # type: ignore[arg-type]
            1,
            beam_orig_b=[0],
            beam_prev_tok=[64],
            beam_gen=[[64]],
            beam_consec_du=[[0]],
            beam_holding=[np.zeros(4, dtype=np.float32)],
            beam_last_active=[np.zeros(4, dtype=np.float64)],
            beam_has_active=[np.zeros(4, dtype=bool)],
            beam_foot=[hold_state.FootStanceState()],
            beam_caches=[{"c": 1}],
            beam_meta_hidden=None,
            weights=[1.0],
            weights_t=torch.tensor([[[1.0]]]),
            blend_mode="probs",
            meta_stacker=None,
            device=dev,
            need_crossed_mask=False,
        )

        # Active runner load_ok=False clears slot
        act_list: list[object] = [_FakeRunner(load_ok=False)]
        bstep.step_batched_beam_ensemble_logits(
            prep,  # type: ignore[arg-type]
            1,
            beam_orig_b=[0],
            beam_prev_tok=[64],
            beam_gen=[[64]],
            beam_consec_du=[[0]],
            beam_holding=[np.zeros(4, dtype=np.float32)],
            beam_last_active=[np.zeros(4, dtype=np.float64)],
            beam_has_active=[np.zeros(4, dtype=bool)],
            beam_foot=[hold_state.FootStanceState()],
            beam_caches=[{"c": 1}],
            beam_meta_hidden=None,
            weights=[1.0],
            weights_t=torch.tensor([[[1.0]]]),
            blend_mode="probs",
            meta_stacker=None,
            device=fake_cuda,  # type: ignore[arg-type]
            need_crossed_mask=False,
            active_runners=act_list,  # type: ignore[arg-type]
        )
        assert act_list[0] is None

        # Active runner owns cache and fails -> re-raises
        r_own = _FakeRunner(fail_run=True)
        with pytest.raises(RuntimeError, match="runner boom"):
            bstep.step_batched_beam_ensemble_logits(
                prep,  # type: ignore[arg-type]
                1,
                beam_orig_b=[0],
                beam_prev_tok=[64],
                beam_gen=[[64]],
                beam_consec_du=[[0]],
                beam_holding=[np.zeros(4, dtype=np.float32)],
                beam_last_active=[np.zeros(4, dtype=np.float64)],
                beam_has_active=[np.zeros(4, dtype=bool)],
                beam_foot=[hold_state.FootStanceState()],
                beam_caches=[r_own.cache],
                beam_meta_hidden=None,
                weights=[1.0],
                weights_t=torch.tensor([[[1.0]]]),
                blend_mode="probs",
                meta_stacker=None,
                device=fake_cuda,  # type: ignore[arg-type]
                need_crossed_mask=False,
                active_runners=[r_own],  # type: ignore[list-item]
            )

        # Unowned runner fails -> evicts and falls back to eager forward_step
        r_fail = _FakeRunner(fail_run=True)
        act_fail: list[object] = [r_fail]
        bstep.step_batched_beam_ensemble_logits(
            prep,  # type: ignore[arg-type]
            1,
            beam_orig_b=[0],
            beam_prev_tok=[64],
            beam_gen=[[64]],
            beam_consec_du=[[0]],
            beam_holding=[np.zeros(4, dtype=np.float32)],
            beam_last_active=[np.zeros(4, dtype=np.float64)],
            beam_has_active=[np.zeros(4, dtype=bool)],
            beam_foot=[hold_state.FootStanceState()],
            beam_caches=[{"c": 1}],
            beam_meta_hidden=None,
            weights=[1.0],
            weights_t=torch.tensor([[[1.0]]]),
            blend_mode="logits",
            meta_stacker=None,
            device=fake_cuda,  # type: ignore[arg-type]
            need_crossed_mask=False,
            active_runners=act_fail,  # type: ignore[arg-type]
        )
        assert act_fail[0] is None
    # Cover optional non-motif-v3 / empty aux_groups / member_indices=None branch
    assert (
        len(
            bstep.step_batched_beam_ensemble_logits(
                types.SimpleNamespace(
                    **{**prep.__dict__, "member_v3_gidx": [None], "compile_step": False}
                ),  # type: ignore[arg-type]
                1,
                beam_orig_b=[0],
                beam_prev_tok=[64],
                beam_gen=[[64]],
                beam_consec_du=[[0]],
                beam_holding=[np.zeros(4, dtype=np.float32)],
                beam_last_active=[np.zeros(4, dtype=np.float64)],
                beam_has_active=[np.zeros(4, dtype=bool)],
                beam_foot=[hold_state.FootStanceState()],
                beam_caches=[{"c": 1}],
                beam_meta_hidden=None,
                weights=[1.0],
                weights_t=torch.tensor([[[1.0]]]),
                blend_mode="logits",
                meta_stacker=None,
                device=dev,
                need_crossed_mask=False,
            )
        )
        == 5
    )
    _ = (orig_from_numpy, runner_mod)
