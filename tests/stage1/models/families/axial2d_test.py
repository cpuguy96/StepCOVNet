from __future__ import annotations

import unittest
from unittest import mock

import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import constants
from stepcovnet.stage1.models.families import axial2d, conformer_blocks
from stepcovnet.stage1.trainers import model_builder


class Axial2dTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in axial2d.__all__))
        for sym in axial2d.__all__:
            self.assertTrue(hasattr(axial2d, sym), sym)

    def test_stage1_axial2d_forward(self) -> None:
        mdl = axial2d.Stage1Axial2DNet(
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            cond_dim=8,
            d_skip=4,
            gla_chunk_size=2,
            feature_dim=16,
        ).eval()
        inputs = {
            "audio": torch.randn(1, 4, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[8.0]]),
            "transient": torch.randn(
                1, 4, constants.CNN_FRAMES_OUT, ddcl_constants.TRANSIENT_FEATURE_DIM
            ),
            "beat_mask": torch.ones(1, 4),
        }
        logits, _aux = mdl.forward_with_aux(inputs)
        self.assertEqual(tuple(logits.shape), (1, 4, 48))
        self.assertEqual(mdl.model_config()["arch"], "stage1_axial_2d")

    def test_forward_beat_grid_and_shared_bpm_parity(self) -> None:
        torch.manual_seed(7)
        mdl = axial2d.Stage1Axial2DNet(
            d_model=16,
            n_heads=2,
            n_layers=2,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            cond_dim=8,
            d_skip=4,
            gla_chunk_size=2,
            feature_dim=16,
            hold_event_head=True,
            use_transient_stream=True,
            use_acoustic_novelty=True,
        ).eval()
        audio = torch.randn(1, 6, constants.CNN_FRAMES_OUT, 16)
        transient = torch.randn(
            1, 6, constants.CNN_FRAMES_OUT, ddcl_constants.TRANSIENT_FEATURE_DIM
        )
        beat_mask = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
        bpm_b = torch.full((3, 1), 135.0)
        diff_b = torch.tensor([[2.0], [6.0], [11.0]])

        with torch.inference_mode():
            prefix = mdl.encode_audio_prefix(
                {
                    "audio": audio,
                    "transient": transient,
                    "beat_mask": beat_mask,
                }
            )
            logits_unshared, aux_unshared = mdl.forward_from_audio_prefix(
                prefix, bpm=bpm_b, difficulty=diff_b
            )
            prefix_shared = dict(prefix)
            prefix_shared["_shared_bpm"] = True
            logits_shared, aux_shared = mdl.forward_from_audio_prefix(
                prefix_shared, bpm=bpm_b, difficulty=diff_b
            )
            self.assertLess(
                float((logits_unshared - logits_shared).abs().max().item()), 5e-6
            )
            assert aux_unshared is not None and aux_shared is not None
            self.assertLess(
                float(
                    (
                        aux_unshared["hold_start_logits"]
                        - aux_shared["hold_start_logits"]
                    )
                    .abs()
                    .max()
                    .item()
                ),
                5e-6,
            )

            blk = mdl.blocks[0]
            h_norm = torch.randn(2, 6, constants.CNN_FRAMES_OUT, 16)
            bm = beat_mask.expand(2, 6)
            win_mask = mdl._build_window_attn_mask(bm)
            self.assertEqual(
                tuple(win_mask.shape),
                (12, 1, 1, 3 * constants.CNN_FRAMES_OUT),
            )
            h_pad = torch.nn.functional.pad(h_norm, (0, 0, 0, 0, 1, 1))
            h_win = torch.cat([h_pad[:, :-2], h_pad[:, 1:-1], h_pad[:, 2:]], dim=2)
            ref = blk.local_grid_attn(
                h_norm.reshape(12, constants.CNN_FRAMES_OUT, 16),
                h_win.reshape(12, 3 * constants.CNN_FRAMES_OUT, 16),
                attn_mask=win_mask,
            )
            fast = blk.local_grid_attn.forward_beat_grid(h_norm, attn_mask=win_mask)
            self.assertLess(float((ref - fast).abs().max().item()), 5e-6)
            self.assertTrue(torch.isfinite(fast).all())

        # PhaseAlignedBarConv NLC parity vs original NCHW Conv1d formula + padded zeros.
        bar = axial2d.PhaseAlignedBarConv(16, dilation=4, dropout=0.0)
        bm_bar = torch.ones(2, 12, dtype=torch.bool)
        bm_bar[0, -3:] = False
        m_2d_b = bm_bar.float().view(2, 12, 1, 1)
        m_bt_b = (
            bm_bar.float()
            .unsqueeze(1)
            .expand(2, constants.CNN_FRAMES_OUT, 12)
            .reshape(2 * constants.CNN_FRAMES_OUT, 1, 12)
        )
        hb = torch.randn(2, 12, constants.CNN_FRAMES_OUT, 16, requires_grad=True)
        hb_fast = bar(hb, bm_bar, m_2d=m_2d_b)
        x_bt_ref = (
            (bar.norm(hb) * m_2d_b)
            .permute(0, 2, 3, 1)
            .reshape(2 * constants.CNN_FRAMES_OUT, 16, 12)
        )
        c_ref = bar.pw(torch.nn.functional.gelu(bar.dw(x_bt_ref) * m_bt_b)) * m_bt_b
        hb_ref = (
            hb + c_ref.reshape(2, constants.CNN_FRAMES_OUT, 16, 12).permute(0, 3, 1, 2)
        ) * m_2d_b
        self.assertLess(float((hb_fast - hb_ref).abs().max().item()), 5e-6)
        self.assertEqual(float(hb_fast[0, -3:].abs().sum().item()), 0.0)
        hb_fast.sum().backward()
        self.assertTrue(hb.grad is not None and torch.isfinite(hb.grad).all())
        self.assertEqual(float(hb.grad[0, -3:].abs().sum().item()), 0.0)

        # Additive float bias mask parity vs bool mask (CUTLASS mem_efficient_sdp SM 7.5).
        win_bool = mdl._build_window_attn_mask(bm_bar)
        win_fp32 = mdl._build_window_attn_mask(bm_bar, dtype=torch.float32)
        self.assertEqual(win_bool.dtype, torch.bool)
        self.assertEqual(win_fp32.dtype, torch.float32)
        self.assertEqual(
            tuple(win_fp32.shape), (24, 1, 1, 3 * constants.CNN_FRAMES_OUT)
        )
        hn = torch.randn(2, 12, constants.CNN_FRAMES_OUT, 16)
        with torch.no_grad():
            o_bool = blk.local_grid_attn.forward_beat_grid(hn, attn_mask=win_bool)
            o_fp32 = blk.local_grid_attn.forward_beat_grid(hn, attn_mask=win_fp32)
        self.assertLess(float((o_bool - o_fp32).abs().max().item()), 5e-6)
        self.assertTrue(torch.isfinite(o_fp32).all())

        # Selective <=16.5 GiB CUDA long-seq activation checkpointing guard & parity.
        import types
        from unittest import mock

        props_16g = types.SimpleNamespace(total_memory=16 * (1024**3))
        props_24g = types.SimpleNamespace(total_memory=24 * (1024**3))
        self.assertFalse(axial2d._should_checkpoint_subbeat_axial(hn, 600))
        with (
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=props_16g,
                autospec=True,
            ),
        ):
            self.assertFalse(axial2d._should_checkpoint_subbeat_axial(hn, 384))
            self.assertTrue(axial2d._should_checkpoint_subbeat_axial(hn, 385))
        with (
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=props_24g,
                autospec=True,
            ),
        ):
            self.assertFalse(axial2d._should_checkpoint_subbeat_axial(hn, 1024))

        # Verify checkpointed Axial2DBlock forward+backward exact parity via public CUDA props.
        blk.train()
        jc = torch.randn(1, 8)
        t_ck = 385
        bm_ck = torch.ones(1, t_ck, dtype=torch.bool)
        ba_mask = torch.ones(1, 1, t_ck, t_ck, dtype=torch.bool)
        wm_ck = mdl._build_window_attn_mask(bm_ck, dtype=torch.float32)
        h_ref = torch.randn(1, t_ck, constants.CNN_FRAMES_OUT, 16, requires_grad=True)
        h_ck = h_ref.detach().clone().requires_grad_(True)
        with (
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=props_24g,
                autospec=True,
            ),
        ):
            y_ref = blk(
                h_ref,
                jc,
                beat_mask=bm_ck,
                beat_attn_mask=ba_mask,
                win_attn_mask=wm_ck,
            )
            y_ref.sum().backward()
        g_ref = h_ref.grad.clone()
        blk.zero_grad(set_to_none=True)
        with (
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=props_16g,
                autospec=True,
            ),
        ):
            y_ck = blk(
                h_ck,
                jc,
                beat_mask=bm_ck,
                beat_attn_mask=ba_mask,
                win_attn_mask=wm_ck,
            )
            y_ck.sum().backward()
        self.assertLess(float((y_ck - y_ref).abs().max().item()), 5e-6)
        self.assertLess(float((h_ck.grad - g_ref).abs().max().item()), 1e-5)

        # Autocast dtype parity (fp32 h_2d + fp32 attn_mask -> bf16 linear/SDPA).
        h_ac = hn.detach().clone().requires_grad_(True)
        h_pad_ac = torch.nn.functional.pad(h_ac, (0, 0, 0, 0, 1, 1))
        h_win_ac = torch.cat(
            [h_pad_ac[:, :-2], h_pad_ac[:, 1:-1], h_pad_ac[:, 2:]], dim=2
        )
        with torch.autocast("cpu", dtype=torch.bfloat16):
            o_grid_ac = blk.local_grid_attn.forward_beat_grid(h_ac, attn_mask=win_fp32)
            o_dir_ac = blk.local_grid_attn(
                h_ac.reshape(24, constants.CNN_FRAMES_OUT, 16),
                h_win_ac.reshape(24, 3 * constants.CNN_FRAMES_OUT, 16),
                attn_mask=win_fp32,
            )
            (o_grid_ac.float().sum() + o_dir_ac.float().sum()).backward()
        self.assertTrue(torch.isfinite(o_grid_ac.float()).all())
        self.assertTrue(torch.isfinite(o_dir_ac.float()).all())
        self.assertTrue(h_ac.grad is not None and torch.isfinite(h_ac.grad).all())

        # checkpoint(use_reentrant=False) + torch.compile(backend="aot_eager") interaction.
        # Keep real Tensor.is_cuda descriptor intact while Dynamo traces inside checkpoint.
        blk.zero_grad(set_to_none=True)
        compiled_sub = torch.compile(
            blk._forward_subbeat_axial_and_pool,
            backend="aot_eager",
            dynamic=None,
        )
        h_cc = h_ref.detach().clone().requires_grad_(True)
        m_2d_c = bm_ck.float().view(1, t_ck, 1, 1)
        m_24_c = (
            bm_ck.float()
            .unsqueeze(-1)
            .expand(1, t_ck, constants.CNN_FRAMES_OUT)
            .reshape(1, t_ck * constants.CNN_FRAMES_OUT, 1)
        )
        m_1_c = bm_ck.float().unsqueeze(-1)

        def _ckpt_compiled(
            h_in: torch.Tensor,
            c_in: torch.Tensor,
            bm_in: torch.Tensor,
            wm_in: torch.Tensor,
            m2d_in: torch.Tensor,
            m24_in: torch.Tensor,
            m1_in: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return compiled_sub(
                h_in,
                c_in,
                beat_mask=bm_in,
                win_attn_mask=wm_in,
                m_2d=m2d_in,
                m_24=m24_in,
                m_bt=None,
                m_1=m1_in,
            )

        y_sub_cc, hb_cc = torch.utils.checkpoint.checkpoint(
            _ckpt_compiled,
            h_cc,
            jc,
            bm_ck,
            wm_ck,
            m_2d_c,
            m_24_c,
            m_1_c,
            use_reentrant=False,
        )
        (y_sub_cc.sum() + hb_cc.sum()).backward()
        self.assertTrue(torch.isfinite(y_sub_cc).all())
        self.assertTrue(torch.isfinite(hb_cc).all())
        self.assertTrue(h_cc.grad is not None and torch.isfinite(h_cc.grad).all())
        g_sub_cc = h_cc.grad.clone()

        blk.zero_grad(set_to_none=True)
        h_ce = h_ref.detach().clone().requires_grad_(True)
        y_sub_ce, hb_ce = blk._forward_subbeat_axial_and_pool(
            h_ce,
            jc,
            beat_mask=bm_ck,
            win_attn_mask=wm_ck,
            m_2d=m_2d_c,
            m_24=m_24_c,
            m_bt=None,
            m_1=m_1_c,
        )
        (y_sub_ce.sum() + hb_ce.sum()).backward()
        self.assertLess(float((y_sub_cc - y_sub_ce).abs().max().item()), 5e-6)
        self.assertLess(float((hb_cc - hb_ce).abs().max().item()), 5e-6)
        self.assertLess(float((g_sub_cc - h_ce.grad).abs().max().item()), 1e-5)

    def test_axial2d_subbeat_factoring_and_selective_compile(self) -> None:
        torch.manual_seed(13)
        mdl = axial2d.Stage1Axial2DNet(
            d_model=16,
            n_heads=2,
            n_layers=3,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            cond_dim=8,
            d_skip=4,
            conformer_interval=3,
            gla_chunk_size=2,
            feature_dim=16,
            use_audio_context=True,
            use_acoustic_novelty=True,
        ).eval()
        keys_before = list(mdl.state_dict().keys())

        # Direct _forward_subbeat_axial parity with full Axial2DBlock subbeat stages.
        blk0 = mdl.blocks[0]
        assert isinstance(blk0, axial2d.Axial2DBlock)
        h_2d = torch.randn(1, 4, constants.CNN_FRAMES_OUT, 16)
        joint_cond = torch.randn(1, 8)
        bm = torch.ones(1, 4, dtype=torch.bool)
        win_mask = mdl._build_window_attn_mask(bm)
        m_2d = torch.ones(1, 4, 1, 1)
        m_24 = torch.ones(1, 4 * constants.CNN_FRAMES_OUT, 1)
        m_bt = torch.ones(constants.CNN_FRAMES_OUT, 1, 4)
        with torch.no_grad():
            sub_out = blk0._forward_subbeat_axial(
                h_2d,
                joint_cond,
                beat_mask=bm,
                win_attn_mask=win_mask,
                m_2d=m_2d,
                m_24=m_24,
                m_bt=m_bt,
            )
        self.assertEqual(tuple(sub_out.shape), tuple(h_2d.shape))

        inputs = {
            "audio": torch.randn(1, 4, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[8.0]]),
            "beat_mask": torch.ones(1, 4),
        }
        with torch.no_grad():
            ref_logits, _ = mdl.forward_with_aux(inputs)

        compiled_mods: list[tuple[torch.nn.Module, object]] = []
        compiled_fns: list[tuple[object, object]] = []

        def _spy_mod_compile(
            self_mod: torch.nn.Module, *args: object, **kwargs: object
        ) -> None:
            del args
            compiled_mods.append((self_mod, kwargs.get("dynamic")))

        orig_torch_compile = torch.compile

        def _spy_torch_compile(fn: object, *args: object, **kwargs: object) -> object:
            del args
            compiled_fns.append((fn, kwargs.get("dynamic")))
            return orig_torch_compile(
                fn, backend="eager", dynamic=kwargs.get("dynamic")
            )  # type: ignore[call-overload]

        with (
            mock.patch.object(
                torch.nn.Module,
                "compile",
                autospec=True,
                side_effect=_spy_mod_compile,
            ),
            mock.patch.object(
                torch, "compile", autospec=True, side_effect=_spy_torch_compile
            ),
        ):
            model_builder.compile_placement_blocks(mdl)
            # Idempotent second call must not re-wrap function compile targets.
            model_builder.compile_placement_blocks(mdl)

        self.assertEqual(list(mdl.state_dict().keys()), keys_before)
        compiled_mod_objs = [m for m, _ in compiled_mods]
        self.assertIn(mdl.beat_mert, compiled_mod_objs)
        self.assertIn(mdl.sub_frontend[0], compiled_mod_objs)
        self.assertIn(mdl.subbeat_skip, compiled_mod_objs)
        # Only Conformer inter_beat_block (block 2) is compiled; BiDelta blocks 0,1 skipped.
        self.assertNotIn(mdl.blocks[0], compiled_mod_objs)
        self.assertNotIn(mdl.blocks[0].inter_beat_block, compiled_mod_objs)
        self.assertNotIn(mdl.blocks[1].inter_beat_block, compiled_mod_objs)
        self.assertIsInstance(
            mdl.blocks[2].inter_beat_block, conformer_blocks.AdaLNZeroConformerBlock
        )
        self.assertIn(mdl.blocks[2].inter_beat_block, compiled_mod_objs)
        self.assertTrue(all(dyn is None for _, dyn in compiled_mods))
        self.assertEqual(
            len(compiled_fns), 16
        )  # 3 subbeat_axial_and_pool + 3 subbeat_bcast + 1 pool_and_onset + 1 fused ctx+novelty + 8 BiDelta prep/finish (scan stays eager)
        self.assertTrue(all(dyn is None for _, dyn in compiled_fns))

        try:
            with torch.no_grad():
                comp_logits, _ = mdl.forward_with_aux(inputs)
            self.assertLess(float((ref_logits - comp_logits).abs().max().item()), 1e-5)
        finally:
            torch._dynamo.reset()

    def test_axial2d_validation_and_default_masks(self) -> None:
        bar = axial2d.PhaseAlignedBarConv(8, dilation=1, dropout=0.0)
        h_2d = torch.randn(1, 4, 24, 8)
        bm = torch.ones(1, 4, dtype=torch.bool)
        self.assertEqual(tuple(bar(h_2d, bm).shape), (1, 4, 24, 8))

        blk = axial2d.Axial2DBlock(8, 2, 8, dropout=0.0)
        out = blk(
            h_2d,
            torch.randn(1, 8),
            beat_mask=bm,
            beat_attn_mask=torch.ones(1, 1, 4, 4, dtype=torch.bool),
            win_attn_mask=torch.ones(4, 1, 24, 72, dtype=torch.bool),
        )
        self.assertEqual(tuple(out.shape), tuple(h_2d.shape))

        base = {
            "d_model": 16,
            "n_heads": 2,
            "n_layers": 1,
            "d_skip": 8,
            "gla_chunk_size": 2,
        }
        bad_cases = [
            {"n_heads": 3},
            {"d_model": 12, "n_heads": 4},  # head_dim=3 odd
            {"n_layers": 0},
            {"drop_path_rate": 1.0},
            {"d_skip": 2},
            {"conformer_interval": -1},
            {"gla_chunk_size": 0},
        ]
        for bad in bad_cases:
            with self.assertRaises(ValueError):
                axial2d.Stage1Axial2DNet(**{**base, **bad})
        sc_m = axial2d.Stage1Axial2DNet(**{**base, "self_cond_prob": 0.5})
        self.assertEqual(sc_m.model_config()["self_cond_prob"], 0.5)

    def test_phase_pool_dw_exact_parity_and_compiled_dynamic_backward(self) -> None:
        torch.manual_seed(29)
        for n_frames in (constants.CNN_FRAMES_OUT, 48):
            blk = axial2d.Axial2DBlock(16, 2, 8, dropout=0.0, n_frames=n_frames).train()
            h_2d = torch.randn(2, 5, n_frames, 16, requires_grad=True)
            h_2d_ref = h_2d.detach().clone().requires_grad_(True)
            bm = torch.tensor(
                [[True, True, True, False, False], [True, True, True, True, True]]
            )
            m_2d = bm.to(dtype=h_2d.dtype).view(2, 5, 1, 1)
            m_1 = bm.to(dtype=h_2d.dtype).unsqueeze(-1)

            out_fast = blk._pool_subbeat_to_beat(h_2d, m_2d, m_1)
            grad_out = torch.randn_like(out_fast)
            out_fast.backward(grad_out)
            assert h_2d.grad is not None and blk.phase_pool_dw.weight.grad is not None
            fast_h_grad = h_2d.grad.detach().clone()
            fast_w_grad = blk.phase_pool_dw.weight.grad.detach().clone()

            blk.zero_grad(set_to_none=True)
            h_pool_ref = (
                blk.phase_pool_dw(
                    (h_2d_ref * m_2d).reshape(10, n_frames, 16).transpose(1, 2)
                )
                .squeeze(-1)
                .reshape(2, 5, 16)
            )
            out_ref = blk.phase_pool_pw(blk.phase_pool_norm(h_pool_ref)) * m_1
            out_ref.backward(grad_out)
            assert (
                h_2d_ref.grad is not None and blk.phase_pool_dw.weight.grad is not None
            )

            self.assertLess(float((out_fast - out_ref).abs().max().item()), 1e-5)
            self.assertLess(
                float((fast_h_grad - h_2d_ref.grad).abs().max().item()), 1e-5
            )
            self.assertLess(
                float((fast_w_grad - blk.phase_pool_dw.weight.grad).abs().max().item()),
                1e-5,
            )

        # Verify compiled Axial2D forward + backward across 2 distinct (B, T) shapes.
        mdl = axial2d.Stage1Axial2DNet(
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            cond_dim=8,
            d_skip=4,
            gla_chunk_size=2,
            feature_dim=16,
            n_frames_per_beat=48,
        ).train()
        orig_compile = torch.compile
        with mock.patch.object(
            torch,
            "compile",
            autospec=True,
            side_effect=lambda fn, **kw: orig_compile(
                fn, backend="eager", dynamic=kw.get("dynamic")
            ),
        ):
            model_builder.compile_placement_blocks(mdl)
        try:
            for bsz, n_beats in ((1, 4), (2, 6)):
                mdl.zero_grad(set_to_none=True)
                logits, _ = mdl.forward_with_aux(
                    {
                        "audio": torch.randn(bsz, n_beats, 48, 16),
                        "bpm": torch.full((bsz,), 140.0),
                        "difficulty": torch.full((bsz,), 0.6),
                        "beat_mask": torch.ones(bsz, n_beats, dtype=torch.bool),
                    }
                )
                logits.square().mean().backward()
                blk0 = mdl.blocks[0]
                assert isinstance(blk0, axial2d.Axial2DBlock)
                self.assertIsNotNone(blk0.phase_pool_dw.weight.grad)
        finally:
            torch._dynamo.reset()


if __name__ == "__main__":
    unittest.main()
