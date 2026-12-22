from __future__ import annotations

import types
import unittest
from unittest import mock

import torch
from torch.nn import functional as nn_func

from stepcovnet.stage2.evaluation import freerun_state
from stepcovnet.stage2.models.baselines import ddcl, ddcl_branches


class SelectionModelsDdclBranchesTest(unittest.TestCase):
    def test_mel_cnn_mert_future_rhythm_and_biaudio_branches(self) -> None:
        torch.manual_seed(6)
        mel_b = ddcl_branches._DdclStepMelBranch(filters=(2, 4))
        self.assertEqual(mel_b(torch.randn(2, 3, 7, 80, 3)).shape[0], 2)

        cnn_b = ddcl_branches._DdclStepCnnEncoder(out_channels=(4, 8))
        self.assertEqual(cnn_b(torch.randn(2, 7, 80, 3)).shape[0], 2)

        mert_b = ddcl_branches._DdclStepMertBranch(
            feature_dim=8, hidden_dim=8, dropout=0.0
        )
        mert_b.eval()
        self.assertEqual(mert_b(torch.randn(2, 3, 2, 8)).shape, (2, 8))
        self.assertEqual(mert_b(torch.randn(2, 3, 5, 8)).shape, (2, 8))

        rhy_b = ddcl_branches._DdclFutureRhythmBranch(
            in_dim=3, hidden_dim=8, dropout=0.0
        )
        self.assertEqual(rhy_b(torch.randn(2, 3, 3)).shape, (2, 8))

        bi = ddcl_branches.BidirectionalAudioRhythmEncoder(
            audio_aux_dim=4,
            d_model=16,
            n_heads=2,
            n_layers=1,
            dropout=0.0,
            context_len=12,
            extra_feat_dim=6,
        )
        bi.eval()
        y_bi = bi(
            torch.rand(2, 5, 4),
            extra_audio_feat=torch.randn(2, 5, 6),
            valid_mask=torch.tensor(
                [[True, True, True, True, False], [True, True, False, False, False]]
            ),
        )
        self.assertEqual(y_bi.shape, (2, 5, 16))

        # Test _precompute_ddcl_audio_features against direct forward_branches mock.
        class _MiniDdclMod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.cnn_encoder = None
                self.past_branch = ddcl_branches._DdclStepMertBranch(8, 8, 0.0)
                self.future_branch = ddcl_branches._DdclStepMertBranch(8, 8, 0.0)
                self.future_rhythm_branch = ddcl_branches._DdclFutureRhythmBranch(
                    3, 8, 0.0
                )

        mod = _MiniDdclMod()
        feats = ddcl_branches._precompute_ddcl_audio_features(
            mod,
            past_audio_seq=torch.randn(1, 6, 4, 2, 8),
            future_audio_seq=torch.randn(1, 6, 4, 2, 8),
            future_rhythm_seq=torch.randn(1, 6, 4, 3),
            step_dtype=torch.float32,
            chunk_size=2,
        )
        self.assertEqual(feats["past_feat"].shape, (1, 6, 8))
        self.assertEqual(feats["future_feat"].shape, (1, 6, 8))
        self.assertEqual(feats["rhythm_feat"].shape, (1, 6, 8))

    def test_precompute_ddcl_padded_mert_matches_unfolded_reference(self) -> None:
        torch.manual_seed(17)

        class _MiniDdclMod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.cnn_encoder = None
                self.past_branch = ddcl_branches._DdclStepMertBranch(8, 12, 0.0)
                self.future_branch = ddcl_branches._DdclStepMertBranch(8, 12, 0.0)
                self.future_rhythm_branch = None

        mod = _MiniDdclMod()
        mod.eval()
        k_steps = 5
        k_pad = k_steps - 1
        max_n = 11
        for win_frames in (2, 5):
            raw = torch.randn(2, max_n, win_frames, 8)
            raw[1, 7:] = 0.0
            valid_mask_2d = torch.ones((2, max_n), dtype=torch.bool)
            valid_mask_2d[1, 7:] = False
            aud_padded = nn_func.pad(raw, (0, 0, 0, 0, k_pad, k_pad))

            past_ref_in = (
                aud_padded[:, : max_n + k_pad]
                .unfold(1, k_steps, 1)
                .movedim(-1, 2)
                .contiguous()
            )
            fut_ref_in = (
                aud_padded[:, k_pad : max_n + 2 * k_pad]
                .unfold(1, k_steps, 1)
                .movedim(-1, 2)
                .flip(2)
                .contiguous()
            )
            v4 = valid_mask_2d.view(2, max_n, 1, 1, 1)
            past_ref_in = past_ref_in * v4
            fut_ref_in = fut_ref_in * v4

            with torch.no_grad():
                ref = ddcl_branches._precompute_ddcl_audio_features(
                    mod,
                    past_audio_seq=past_ref_in,
                    future_audio_seq=fut_ref_in,
                    step_dtype=torch.float32,
                    chunk_size=4,
                )
                fast = ddcl_branches.precompute_ddcl_padded_mert_features(
                    mod,
                    aud_padded=aud_padded,
                    k_steps=k_steps,
                    max_n=max_n,
                    valid_mask_2d=valid_mask_2d,
                    step_dtype=torch.float32,
                    chunk_steps=4,
                )
            torch.testing.assert_close(
                fast["past_feat"], ref["past_feat"], atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                fast["future_feat"], ref["future_feat"], atol=1e-5, rtol=1e-5
            )

    def test_resolve_ddcl_audio_chunk_steps_bounds_constrained_cuda(self) -> None:
        fake_props = types.SimpleNamespace(total_memory=8 * (1024**3))
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=fake_props,
                autospec=True,
            ),
        ):
            cs_tight = freerun_state.resolve_ddcl_audio_chunk_steps(
                30,
                9,
                (7, 1024),
                device=torch.device("cuda:0"),
                amp_dtype=torch.float16,
            )
        self.assertGreaterEqual(cs_tight, 8)
        self.assertLessEqual(cs_tight, 20)

    def test_ddcl_branches_edge_cases_and_validation(self) -> None:
        bi = ddcl_branches.BidirectionalAudioRhythmEncoder(
            audio_aux_dim=4, d_model=18, n_heads=4, n_layers=1, dropout=0.0
        )
        self.assertEqual(bi.n_heads, 3)

        class _MiniMert(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.cnn_encoder = None
                self.past_branch = ddcl_branches._DdclStepMertBranch(8, 8, 0.0)
                self.future_branch = ddcl_branches._DdclStepMertBranch(8, 8, 0.0)
                self.future_rhythm_branch = ddcl_branches._DdclFutureRhythmBranch(
                    3, 8, 0.0
                )

        mert_mod = _MiniMert()
        empty = ddcl_branches.precompute_ddcl_padded_mert_features(
            mert_mod,
            aud_padded=torch.zeros(1, 2, 2, 8),
            k_steps=1,
            max_n=0,
        )
        self.assertEqual(empty["past_feat"].shape, (1, 0, 0))
        with self.assertRaises(ValueError):
            ddcl_branches._precompute_ddcl_audio_features(mert_mod)

        class _MiniNoAudioRhy(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.cnn_encoder = None
                self.past_branch = None
                self.future_branch = None
                self.future_rhythm_branch = ddcl_branches._DdclFutureRhythmBranch(
                    3, 8, 0.0
                )

        with self.assertRaises(ValueError):
            ddcl_branches._precompute_ddcl_audio_features(_MiniNoAudioRhy())

        cnn_mod = ddcl.DdclSelectionModel(
            aux_dim=4,
            audio_feature_type="mel",
            audio_radius=3,
            lstm_units=16,
            lstm_layers=1,
            fc_dims=(16, 16),
            fc_dropout=0.0,
            use_cnn_audio=True,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
        )
        cnn_mod.eval()
        with self.assertRaises(ValueError):
            ddcl_branches._precompute_ddcl_audio_features(cnn_mod)
        past_mel = torch.randn(1, 2, 3, 7, 80, 3)
        pre_cnn = ddcl_branches._precompute_ddcl_audio_features(
            cnn_mod, past_audio_seq=past_mel, chunk_size=1
        )
        self.assertEqual(pre_cnn["cnn_feat"].shape[:2], (1, 2))
        out_cnn = cnn_mod(
            torch.zeros((1, 2), dtype=torch.long),
            torch.zeros((1, 2, 4)),
            precomputed_audio_feats={"cnn_feat": pre_cnn["cnn_feat"][:, -1]},
        )
        self.assertEqual(out_cnn["logits"].shape, (1, 256))

        with self.assertRaises(ValueError):
            ddcl_branches.resolve_ddcl_target_steps(
                cnn_mod,
                past_audio=None,
                future_rhythm=None,
                motif_cand_feats=None,
                target_steps=0,
            )
        self.assertEqual(
            ddcl_branches.resolve_ddcl_target_steps(
                cnn_mod,
                past_audio=None,
                future_rhythm=None,
                motif_cand_feats=None,
                target_steps=None,
                precomputed_audio_feats={"cnn_feat": torch.zeros(1, 3, 4)},
            ),
            3,
        )
        self.assertEqual(
            ddcl_branches.resolve_ddcl_target_steps(
                cnn_mod,
                past_audio=None,
                future_rhythm=torch.zeros(1, 4, 2, 3),
                motif_cand_feats=None,
                target_steps=None,
            ),
            4,
        )
        self.assertEqual(
            ddcl_branches.resolve_ddcl_target_steps(
                cnn_mod,
                past_audio=None,
                future_rhythm=None,
                motif_cand_feats=torch.zeros(1, 5, 2, 10),
                target_steps=None,
            ),
            5,
        )
        # 6D mel past_audio resolves trailing target steps (shape[1]).
        self.assertEqual(
            ddcl_branches.resolve_ddcl_target_steps(
                cnn_mod,
                past_audio=torch.zeros(1, 3, 2, 7, 80, 3),
                future_rhythm=None,
                motif_cand_feats=None,
                target_steps=None,
            ),
            3,
        )
        # Single-target raw CNN audio path (no precomputed_audio_feats).
        out_cnn_raw = cnn_mod(
            torch.zeros((1, 2), dtype=torch.long),
            torch.zeros((1, 2, 4)),
            past_audio=torch.randn(1, 3, 7, 80, 3),
        )
        self.assertEqual(out_cnn_raw["logits"].shape, (1, 256))

        # Audio-less single-target path with no copy delta.
        none_mod = ddcl.DdclSelectionModel(
            aux_dim=4,
            audio_feature_type="none",
            lstm_units=16,
            lstm_layers=1,
            fc_dims=(16, 16),
            fc_dropout=0.0,
        ).eval()
        out_none = none_mod(
            torch.zeros((1, 2), dtype=torch.long),
            torch.zeros((1, 2, 4)),
        )
        self.assertEqual(out_none["logits"].shape, (1, 256))


if __name__ == "__main__":
    unittest.main()
