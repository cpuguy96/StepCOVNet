"""Tests for static cache resets, batched ensembles, doublestep penalty, and VRAM guards."""

from __future__ import annotations

import unittest
from typing import Any
from unittest import mock

import numpy as np
import torch

from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
    meta_stacker,
    models,
    motif,
)
from tests.selection._freerun_cache_helpers import (
    _build_model_and_exp,
    _make_ds_cfg,
    _make_model_cfg,
    _make_synthetic_chart,
)


class FreerunCacheResetDoublestepTest(unittest.TestCase):
    """Tests for static cache resets, batched ensembles, doublestep penalty, and VRAM guards."""

    def test_static_cache_and_song_reset_parity_across_all_families(self) -> None:
        """Static freerun caches (+0-D tensor step_idx & song reset) match dynamic."""
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            cpu = torch.device("cpu")
            families = (
                (constants.MODEL_TYPE_DDC, 0),
                (constants.MODEL_TYPE_DDCL, 0),
                (constants.MODEL_TYPE_K4_DDCL, 0),
                (constants.MODEL_TYPE_K4_DDCL, 2),
                (constants.MODEL_TYPE_ITGPT, 0),
                (constants.MODEL_TYPE_K4_ITGPT, 0),
                (constants.MODEL_TYPE_K4_GLA, 0),
            )
            bucket_len = 24
            bsz = 2
            n_roll = 10

            def _make_inputs(
                mdl_i: torch.nn.Module,
                ds_i: config.SelectionDatasetConfig,
                mc_i: config.SelectionModelConfig,
                song_seed: int,
            ) -> dict[str, object]:
                rng = np.random.default_rng(song_seed)
                n_s = 12
                aux_pad = torch.from_numpy(
                    rng.standard_normal((bsz, n_s, ds_i.aux_dim)).astype(np.float32)
                )
                valid_pad = torch.ones((bsz, bucket_len), dtype=torch.bool)
                valid_pad[:, n_s:] = False
                pre_audio = None
                pre_biaudio = None
                ddc_sme = None
                ddcl_paf = None
                mdl_any: Any = mdl_i
                if mc_i.model_type in constants.DDCL_MODEL_TYPES:
                    k_s = int(ds_i.ddcl_audio_steps)
                    sa = rng.standard_normal((bsz, n_s, 3, 16)).astype(np.float32)
                    fr = rng.standard_normal((bsz, n_s, k_s, 3)).astype(np.float32)
                    mb = [
                        evaluation._FreeRunChartState(
                            orig_idx=bi,
                            chart=_make_synthetic_chart(
                                n_s, seed=song_seed + bi, song_key=f"s{song_seed}_{bi}"
                            ),
                            n_steps=n_s,
                            aux_base=aux_pad[bi].numpy(),
                            step_audio_full=sa[bi],
                            motif_idx=None,
                            holding=np.zeros(4, dtype=np.float32),
                            last_active_beat=np.zeros(4, dtype=np.float64),
                            has_active=np.zeros(4, dtype=bool),
                            foot_state=hold_state.FootStanceState(),
                            generated=[],
                            rng=np.random.default_rng(1),
                            aux_hist=np.zeros((n_s, ds_i.aux_dim), dtype=np.float32),
                            cand_feats_hist=None,
                            cand_targets_hist=None,
                            cand_valid_hist=None,
                            ddcl_future_rhythm=fr[bi],
                        )
                        for bi in range(bsz)
                    ]
                    ddcl_paf = evaluation._precompute_ddcl_chunked_audio(
                        mdl_i,
                        mb,
                        device=cpu,
                        amp_dtype=None,
                        has_audio=True,
                        use_future_rhythm=True,
                        k_steps=k_s,
                        tail_shape=(3, 16),
                        aud_dtype=np.float32,
                        chunk_steps=8,
                    )
                    if mc_i.use_biaudio_encoder:
                        pre_biaudio = mdl_any.encode_biaudio_context(aux_pad)
                elif mc_i.model_type == constants.MODEL_TYPE_DDC:
                    sm_t = torch.from_numpy(
                        rng.standard_normal((bsz, n_s, 5, 16)).astype(np.float32)
                    )
                    ddc_sme = mdl_any.encode_step_mert(sm_t, torch.float32)
                    pre_biaudio = mdl_any.encode_biaudio_context(
                        aux_pad, step_mert_emb=ddc_sme
                    )
                else:
                    aud_t = torch.from_numpy(
                        rng.standard_normal((bsz, n_s, 5, 16)).astype(np.float32)
                    )
                    pre_audio, _ = mdl_any.encode_audio_context(aud_t, aux_pad)
                    if mc_i.use_biaudio_encoder:
                        pre_biaudio = mdl_any.encode_biaudio_context(
                            aux_pad, audio_ctx=pre_audio
                        )
                return {
                    "valid_pad_t": valid_pad,
                    "aux_pad_t": aux_pad,
                    "pre_audio_ctx": pre_audio,
                    "pre_biaudio_ctx": pre_biaudio,
                    "ddc_pre_step_mert": ddc_sme,
                    "ddcl_pre_audio_feats": ddcl_paf,
                }

            def _compare_roll(
                mdl_i: torch.nn.Module,
                ds_i: config.SelectionDatasetConfig,
                mc_i: config.SelectionModelConfig,
                mt_i: str,
                attn_i: int,
                dyn_c: dict[str, object],
                stat_c: dict[str, object],
                r_seed: int,
            ) -> None:
                cand_slots = config.effective_motif_v3_num_candidates(ds_i, mc_i)
                cand_dim = config.effective_motif_v3_cand_dim(ds_i, mc_i)
                rng_r = np.random.default_rng(r_seed)
                max_diff = 0.0
                mdl_any: Any = mdl_i
                for t_i in range(n_roll):
                    tok = torch.from_numpy(
                        rng_r.integers(
                            0, constants.N_ARROW_CLASSES, size=(bsz, 1), dtype=np.int64
                        )
                    )
                    ax = torch.from_numpy(
                        rng_r.standard_normal((bsz, 1, ds_i.aux_dim)).astype(np.float32)
                    )
                    cf = torch.from_numpy(
                        rng_r.standard_normal((bsz, 1, cand_slots, cand_dim)).astype(
                            np.float32
                        )
                    )
                    ct = torch.from_numpy(
                        rng_r.integers(
                            0, 5, size=(bsz, 1, cand_slots, 4), dtype=np.int64
                        )
                    )
                    cv = torch.ones((bsz, 1, cand_slots), dtype=torch.bool)
                    with torch.no_grad():
                        o_d, dyn_c = mdl_any.forward_step(
                            tok,
                            ax,
                            dyn_c,
                            step_idx=t_i,
                            motif_cand_feats=cf,
                            motif_cand_targets=ct,
                            motif_cand_valid=cv,
                        )
                        o_s, stat_c = mdl_any.forward_step(
                            tok,
                            ax,
                            stat_c,
                            step_idx=torch.tensor(t_i, dtype=torch.long),
                            motif_cand_feats=cf,
                            motif_cand_targets=ct,
                            motif_cand_valid=cv,
                        )
                    ld = (
                        o_d["logits"][:, -1]
                        if o_d["logits"].ndim == 3
                        else o_d["logits"]
                    )
                    ls = (
                        o_s["logits"][:, -1]
                        if o_s["logits"].ndim == 3
                        else o_s["logits"]
                    )
                    max_diff = max(max_diff, float((ld - ls).abs().max().item()))
                self.assertLess(
                    max_diff, 1e-5, f"{mt_i}(attn={attn_i}) max_diff={max_diff}"
                )

            for idx, (mt, attn_layers) in enumerate(families):
                with self.subTest(model_type=mt, attn_layers=attn_layers):
                    torch.manual_seed(900 + idx)
                    ds = _make_ds_cfg(context_len=12)
                    mc = _make_model_cfg(mt)
                    if mt == constants.MODEL_TYPE_K4_DDCL:
                        mc = config.SelectionModelConfig(
                            **{**mc.__dict__, "ddcl_attn_layers": attn_layers}
                        )
                    exp = config.SelectionExperimentConfig(
                        dataset=ds, model=mc, run=config.SelectionRunConfig()
                    )
                    mdl = models.build_selection_model(exp).eval()

                    in1 = _make_inputs(mdl, ds, mc, 1000 + idx)
                    dyn1 = evaluation._init_member_cache_padded(
                        mdl,
                        ds,
                        mc,
                        batch_size=bsz,
                        bucket_len=bucket_len,
                        device=cpu,
                        amp_dtype=None,
                        act_dtype=torch.float32,
                        static_cache=False,
                        **in1,  # type: ignore[arg-type]
                    )
                    stat = evaluation._init_member_cache_padded(
                        mdl,
                        ds,
                        mc,
                        batch_size=bsz,
                        bucket_len=bucket_len,
                        device=cpu,
                        amp_dtype=None,
                        act_dtype=torch.float32,
                        static_cache=True,
                        **in1,  # type: ignore[arg-type]
                    )
                    _compare_roll(mdl, ds, mc, mt, attn_layers, dyn1, stat, 5000 + idx)

                    # Song-2 reset via _copy_static_song_cache_inputs must restore parity.
                    in2 = _make_inputs(mdl, ds, mc, 2000 + idx)
                    dyn2 = evaluation._init_member_cache_padded(
                        mdl,
                        ds,
                        mc,
                        batch_size=bsz,
                        bucket_len=bucket_len,
                        device=cpu,
                        amp_dtype=None,
                        act_dtype=torch.float32,
                        static_cache=False,
                        **in2,  # type: ignore[arg-type]
                    )
                    fresh_in2 = evaluation._init_member_cache_padded(
                        mdl,
                        ds,
                        mc,
                        batch_size=bsz,
                        bucket_len=bucket_len,
                        device=cpu,
                        amp_dtype=None,
                        act_dtype=torch.float32,
                        static_cache=False,
                        **in2,  # type: ignore[arg-type]
                    )
                    self.assertTrue(
                        evaluation._copy_static_song_cache_inputs(
                            stat, fresh_in2, batch_size=bsz
                        )
                    )
                    _compare_roll(mdl, ds, mc, mt, attn_layers, dyn2, stat, 6000 + idx)
        finally:
            torch.set_num_threads(prev_threads)

    def test_batched_ensemble_matches_serial_with_meta_stacker_and_distinct_backbones(
        self,
    ) -> None:
        """Batched ensemble matches serial across mixed lengths, seeds, meta_stacker & audio_ids."""
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            cpu = torch.device("cpu")
            fams = (
                constants.MODEL_TYPE_DDC,
                constants.MODEL_TYPE_K4_DDCL,
                constants.MODEL_TYPE_K4_ITGPT,
                constants.MODEL_TYPE_K4_GLA,
            )
            members = [
                _build_model_and_exp(mt, context_len=12, seed=810 + i)
                for i, mt in enumerate(fams)
            ]
            # Deliberately give member 0 vs 1..3 distinct audio arrays to cover audio_id cache key.
            charts_by_song: list[list[datasets.SelectionChart]] = []
            for s_idx, n_s in enumerate((14, 9, 11)):
                c_a = _make_synthetic_chart(
                    n_s, seed=3100 + s_idx, song_key=f"ens_b/{s_idx}"
                )
                rng_b = np.random.default_rng(4100 + s_idx)
                alt_audio = rng_b.standard_normal(c_a.load_song_audio().shape).astype(
                    np.float32
                )  # type: ignore[union-attr]
                c_b = datasets.SelectionChart(
                    song_key=c_a.song_key,
                    difficulty=c_a.difficulty,
                    meter=c_a.meter,
                    bpm=c_a.bpm,
                    density=c_a.density,
                    times_sec=c_a.times_sec,
                    beats=c_a.beats,
                    arrow_codes=c_a.arrow_codes,
                    delta_beat_prev=c_a.delta_beat_prev,
                    delta_beat_next=c_a.delta_beat_next,
                    beat_phase=c_a.beat_phase,
                    hold_states=c_a.hold_states,
                    audio_path="",
                    _song_audio_loader=lambda frames=alt_audio: frames,
                )
                charts_by_song.append([c_a, c_b, c_a, c_a])

            torch.manual_seed(999)
            ms = meta_stacker.CausalEnsembleMetaStacker(
                n_models=len(members),
                top_k=16,
                seq_dim=16,
                model_families=fams,
                weights=(0.25, 0.25, 0.25, 0.25),
            ).eval()
            seeds = [101, 102, 103]

            for greedy in (True, False):
                with self.subTest(greedy=greedy):
                    batched = (
                        evaluation.generate_charts_ensemble_autoregressive_batched(
                            members,
                            charts_by_song,
                            [0.25, 0.25, 0.25, 0.25],
                            device=cpu,
                            greedy=greedy,
                            temperature=0.9,
                            top_p=0.95,
                            enforce_validity=True,
                            crossover_penalty=1.0,
                            doublestep_penalty=3.0,
                            note_kind_rate_control=not greedy,
                            seeds=seeds,
                            meta_stacker=ms,
                            compile_step=False,
                        )
                    )
                    for i, variants in enumerate(charts_by_song):
                        serial = evaluation.generate_chart_ensemble_autoregressive(
                            members,
                            variants,
                            [0.25, 0.25, 0.25, 0.25],
                            device=cpu,
                            greedy=greedy,
                            temperature=0.9,
                            top_p=0.95,
                            enforce_validity=True,
                            crossover_penalty=1.0,
                            doublestep_penalty=3.0,
                            note_kind_rate_control=not greedy,
                            seed=seeds[i],
                            meta_stacker=ms,
                            compile_step=False,
                        )
                        np.testing.assert_array_equal(batched[i], serial)
        finally:
            torch.set_num_threads(prev_threads)

    def test_incremental_update_consec_du_matches_causal_counts(self) -> None:
        """motif.update_consec_du matches motif._causal_consec_du_counts exactly."""
        rng = np.random.default_rng(77)
        codes = rng.integers(0, constants.N_ARROW_CLASSES, size=64, dtype=np.int64)
        batch_counts = motif._causal_consec_du_counts(codes, int(codes.size))
        cur = 0
        inc_counts: list[int] = []
        for code in codes:
            inc_counts.append(min(cur, 3))
            cur = motif.update_consec_du(cur, int(code))
        np.testing.assert_array_equal(
            np.asarray(inc_counts, dtype=np.int64), batch_counts
        )

    def test_doublestep_penalty_exact_masking_and_noop(self) -> None:
        """_apply_doublestep_penalty targets only hold-coincident doublesteps."""
        rng = np.random.default_rng(123)
        logits = rng.standard_normal(constants.N_ARROW_CLASSES).astype(np.float32)
        ds_state = hold_state.FootStanceState(
            last_foot="L",
            foot_l_panel=0,
            foot_r_panel=3,
            held_owner=((3, "R"),),
            prev_panel=0,
        )
        out = evaluation._apply_doublestep_penalty(logits, ds_state, penalty=3.0)
        diffs = logits - out

        # Single presses on panels != 0 leaving panel 3 held are penalized by 3.0.
        for code in (16, 4, 32, 8):  # D-tap, U-tap, D-hold, U-hold
            self.assertAlmostEqual(float(diffs[code]), 3.0, places=5)

        # Release-before/on-step, same-panel repeat, jumps, and release-only stay untouched.
        for code in (
            19,
            7,
            64,
            128,
            80,
            3,
            0,
        ):  # 19=0103, 7=0013, 64=1000, 80=1100, 3=0003
            self.assertAlmostEqual(float(diffs[code]), 0.0, places=5)

        # No-ops: disabled penalty, empty holds, or held panel owned by last_foot.
        self.assertIs(
            evaluation._apply_doublestep_penalty(logits, ds_state, penalty=0.0), logits
        )
        no_hold_state = hold_state.FootStanceState(
            last_foot="L", foot_l_panel=0, foot_r_panel=3, held_owner=(), prev_panel=0
        )
        self.assertIs(
            evaluation._apply_doublestep_penalty(logits, no_hold_state, penalty=3.0),
            logits,
        )
        same_foot_hold = hold_state.FootStanceState(
            last_foot="L",
            foot_l_panel=0,
            foot_r_panel=3,
            held_owner=((0, "L"),),
            prev_panel=0,
        )
        self.assertIs(
            evaluation._apply_doublestep_penalty(logits, same_foot_hold, penalty=3.0),
            logits,
        )

    def test_doublestep_penalty_klein4_mirror_equivariance(self) -> None:
        """_apply_doublestep_penalty commutes identically with all 4 Klein-4 mirrors."""
        rng = np.random.default_rng(456)
        logits = rng.standard_normal(constants.N_ARROW_CLASSES).astype(np.float32)
        states = (
            hold_state.FootStanceState(
                last_foot="L",
                foot_l_panel=0,
                foot_r_panel=3,
                held_owner=((3, "R"),),
                prev_panel=0,
            ),
            hold_state.FootStanceState(
                last_foot="R",
                foot_l_panel=2,
                foot_r_panel=1,
                held_owner=((2, "L"),),
                prev_panel=1,
            ),
            hold_state.FootStanceState(
                last_foot="L",
                foot_l_panel=2,
                foot_r_panel=0,
                held_owner=((0, "R"),),
                prev_panel=2,
            ),
        )
        for st in states:
            orig_out = evaluation._apply_doublestep_penalty(logits, st, penalty=3.0)
            for mode in range(4):
                p_perm = constants.MIRROR_PANEL_PERMS[mode]
                a_perm = constants.MIRROR_TABLES[mode]
                swap_lr = mode in (1, 3)

                def _swap_foot(f: str | None, *, do_swap: bool = swap_lr) -> str | None:
                    if not do_swap or f not in ("L", "R"):
                        return f
                    return "R" if f == "L" else "L"

                mir_l = st.foot_r_panel if swap_lr else st.foot_l_panel
                mir_r = st.foot_l_panel if swap_lr else st.foot_r_panel
                mir_st = hold_state.FootStanceState(
                    last_foot=_swap_foot(st.last_foot),
                    foot_l_panel=int(p_perm[mir_l]) if mir_l is not None else None,
                    foot_r_panel=int(p_perm[mir_r]) if mir_r is not None else None,
                    held_owner=tuple(
                        sorted(
                            (int(p_perm[p_h]), _swap_foot(owner) or owner)
                            for p_h, owner in st.held_owner
                        )
                    ),
                    prev_panel=(
                        int(p_perm[st.prev_panel])
                        if st.prev_panel is not None
                        else None
                    ),
                )
                mir_logits = hold_state.mirror_class_distribution(logits, mode)
                mir_out = evaluation._apply_doublestep_penalty(
                    mir_logits, mir_st, penalty=3.0
                )
                np.testing.assert_allclose(mir_out[a_perm], orig_out, atol=1e-6)

    def test_evict_stale_static_runners_keeps_only_active_shape(self) -> None:
        """_evict_stale_static_runners keeps only the active `(b_cnt, bucket_len)` entry."""
        mdl = torch.nn.Linear(4, 4)
        exp = config.SelectionExperimentConfig(
            dataset=_make_ds_cfg(16),
            model=_make_model_cfg(constants.MODEL_TYPE_ITGPT),
            run=config.SelectionRunConfig(),
        )
        key_old_b8 = (8, 1024, torch.bfloat16, True, 4, 8, True, 16)
        key_old_b16 = (16, 1024, torch.bfloat16, True, 4, 8, True, 16)
        key_active = (16, 2048, torch.bfloat16, True, 4, 8, True, 16)
        try:
            evaluation._STATIC_STEP_RUNNER_CACHE[mdl] = {
                key_old_b8: Any,  # type: ignore[dict-item]
                key_old_b16: Any,  # type: ignore[dict-item]
                key_active: Any,  # type: ignore[dict-item]
            }
            evicted = evaluation._evict_stale_static_runners(
                [(mdl, exp)],
                b_cnt=16,
                bucket_len=2048,
                device=torch.device("cpu"),
            )
            self.assertEqual(evicted, 2)
            self.assertEqual(
                list(evaluation._STATIC_STEP_RUNNER_CACHE[mdl].keys()), [key_active]
            )
        finally:
            evaluation._STATIC_STEP_RUNNER_CACHE.pop(mdl, None)

    def test_guard_cuda_vram_headroom_and_reset_static_mutable_state(self) -> None:
        """_guard_cuda_vram_headroom evicts on low VRAM; _reset_static_mutable_state scrubs cache."""
        mdl = torch.nn.Linear(4, 4)
        exp = config.SelectionExperimentConfig(
            dataset=_make_ds_cfg(16),
            model=_make_model_cfg(constants.MODEL_TYPE_ITGPT),
            run=config.SelectionRunConfig(),
        )
        key_stale = (16, 1024, torch.bfloat16, True, 4, 8, True, 16)
        flushes_before = evaluation.get_static_step_runner_stats()["vram_guard_flushes"]
        try:
            evaluation._STATIC_STEP_RUNNER_CACHE[mdl] = {key_stale: Any}  # type: ignore[dict-item]
            with mock.patch.object(
                evaluation,
                "_cuda_vram_snapshot",
                return_value=(3.5, 6.0, 2.59, 8.59),
            ):
                triggered = evaluation._guard_cuda_vram_headroom(
                    [(mdl, exp)], b_cnt=16, bucket_len=2048, device=torch.device("cuda")
                )
            self.assertFalse(triggered)
            self.assertIn(key_stale, evaluation._STATIC_STEP_RUNNER_CACHE[mdl])

            with mock.patch.object(
                evaluation,
                "_cuda_vram_snapshot",
                side_effect=[(5.2, 7.8, 0.70, 8.59), (4.0, 4.5, 4.09, 8.59)],
            ):
                triggered = evaluation._guard_cuda_vram_headroom(
                    [(mdl, exp)], b_cnt=16, bucket_len=2048, device=torch.device("cuda")
                )
            self.assertTrue(triggered)
            self.assertEqual(evaluation._STATIC_STEP_RUNNER_CACHE[mdl], {})
            self.assertEqual(
                evaluation.get_static_step_runner_stats()["vram_guard_flushes"],
                flushes_before + 1,
            )
        finally:
            evaluation._STATIC_STEP_RUNNER_CACHE.pop(mdl, None)

        ph = torch.ones((1, 4, 8), dtype=torch.float32)
        pc = torch.full((1, 4, 8), 2.0, dtype=torch.float32)
        dst_cache: dict[str, Any] = {
            "prefill_snapshot": {"lstm": (ph, pc)},
            "lstm_hidden": (
                torch.zeros((1, 8, 8), dtype=torch.float32),
                torch.zeros((1, 8, 8), dtype=torch.float32),
            ),
            "layer_states": [{"state": torch.ones((2, 4), dtype=torch.float32)}],
            "attn_kv_caches": [
                {
                    "k": torch.ones((2, 1, 4, 4)),
                    "v": torch.ones((2, 1, 4, 4)),
                    "step_of_slot": torch.tensor([0, 1, -1, -1], dtype=torch.long),
                }
            ],
            "memory_state": {
                "prev_h": torch.ones((2, 4)),
                "arrow_buf": torch.ones((2, 4)),
            },
        }
        evaluation._reset_static_mutable_state(dst_cache, batch_size=2)
        torch.testing.assert_close(dst_cache["lstm_hidden"][0], ph.repeat(1, 2, 1))
        torch.testing.assert_close(dst_cache["lstm_hidden"][1], pc.repeat(1, 2, 1))
        self.assertEqual(float(dst_cache["layer_states"][0]["state"].abs().sum()), 0.0)
        self.assertEqual(float(dst_cache["attn_kv_caches"][0]["k"].abs().sum()), 0.0)
        self.assertEqual(
            dst_cache["attn_kv_caches"][0]["step_of_slot"].tolist(), [-1, -1, -1, -1]
        )
        self.assertEqual(float(dst_cache["memory_state"]["prev_h"].abs().sum()), 0.0)
        self.assertEqual(float(dst_cache["memory_state"]["arrow_buf"].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
