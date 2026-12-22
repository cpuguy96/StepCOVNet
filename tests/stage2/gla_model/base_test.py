from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2 import constants
from stepcovnet.stage2.models.families.gla import base, blocks, layers


class SelectionGlaBaseTest(unittest.TestCase):
    def test_normalize_step_inputs_step_pos_and_slice_state_entry(self) -> None:
        toks_1d = torch.tensor([1, 300])
        aux_2d = torch.randn(2, 6)
        t_out, a_out, at_out = base._BaseGlaSelectionModel._normalize_step_inputs(
            toks_1d, aux_2d, None
        )
        self.assertEqual(t_out.shape, (2, 1))
        self.assertEqual(int(t_out[1, 0].item()), constants.VOCAB_SIZE - 1)
        self.assertEqual(a_out.shape, (2, 1, 6))
        self.assertIs(at_out, a_out)
        _, _, at_step = base._BaseGlaSelectionModel._normalize_step_inputs(
            toks_1d, aux_2d, aux_2d
        )
        self.assertEqual(at_step.shape, (2, 1, 6))

        step_pos = torch.arange(16, dtype=torch.float32).view(1, 4, 4)
        self.assertIsNone(
            base._BaseGlaSelectionModel._step_pos_at(None, 0, torch.float32)
        )
        p_int = base._BaseGlaSelectionModel._step_pos_at(step_pos, 10, torch.float32)
        p_ten = base._BaseGlaSelectionModel._step_pos_at(
            step_pos, torch.tensor(10), torch.float32
        )
        assert p_int is not None and p_ten is not None
        torch.testing.assert_close(p_int, p_ten)
        self.assertEqual(p_int.shape, (1, 1, 4))

        cls = base._BaseGlaSelectionModel
        self.assertIsNone(cls._slice_state_entry(None, 1))
        kv_dict = {
            "k": torch.zeros(3, 4),
            "v": torch.ones(3, 4),
            "step_of_slot": torch.arange(4),
        }
        sliced_kv = cls._slice_state_entry(kv_dict, 2)
        self.assertEqual(sliced_kv["k"].shape, (2, 4))
        self.assertEqual(sliced_kv["step_of_slot"].shape, (4,))
        self.assertEqual(
            cls._slice_state_entry({"state": torch.zeros(3, 2)}, 2)["state"].shape,
            (2, 2),
        )
        self.assertEqual(
            cls._slice_state_entry((torch.zeros(3, 2), torch.ones(3, 1)), 2)[1].shape,
            (2, 1),
        )
        mixed = cls._slice_state_entry({"t": torch.zeros(3, 2), "tag": "ok"}, 2)
        self.assertEqual(mixed["t"].shape, (2, 2))
        self.assertEqual(mixed["tag"], "ok")
        self.assertEqual(cls._slice_state_entry(torch.zeros(3, 2), 2).shape, (2, 2))

    def test_init_shared_audio_and_heads_and_base_freerun_cache(self) -> None:
        torch.manual_seed(31)

        class _DummyGla(base._BaseGlaSelectionModel):
            def __init__(self) -> None:
                super().__init__()
                self._init_shared_audio_and_heads(
                    aux_dim=6,
                    audio_feature_type="none",
                    context_len=8,
                    audio_radius=2,
                    d_model=16,
                    n_heads=4,
                    n_audio_layers=1,
                    cnn_hidden=8,
                    dropout=0.0,
                    audio_dropout=0.0,
                    use_rvq=False,
                    rvq_num_quantizers=1,
                    rvq_codebook_size=4,
                    rvq_commitment_weight=0.25,
                    use_small_audio_encoder=False,
                    use_mert_attack_sustain=False,
                    use_abs_pos=True,
                    use_aligned_audio_fusion=False,
                    use_aux_head_skip=True,
                    aux_head_skip_dim=8,
                    audio_aux_indices=(0, 1, 2),
                    mert_dim=8,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=8,
                    motif_v3_cand_dim=16,
                    use_biaudio_encoder=True,
                    biaudio_layers=1,
                    use_causal_song_memory=True,
                    causal_song_memory_dim=8,
                    audio_dim=16,
                    fusion_dim=16,
                    audio_heads=2,
                    head_dim_heads=4,
                )
                self.k4_head = layers.K4EquivariantHead(16)

        m = _DummyGla().eval()
        aux = torch.rand(2, 4, 6)
        step_pos = torch.nn.Parameter(torch.zeros(1, 8, 16))
        cache = m._init_base_freerun_cache(
            aux,
            step_audio=None,
            audio_ctx=None,
            biaudio_ctx=None,
            valid_mask=None,
            step_pos=step_pos,
            target_dtype=torch.float32,
            max_steps=4,
            static_cache=True,
        )
        sliced = m._slice_base_freerun_cache(cache, 1)
        self.assertEqual(sliced["biaudio_delta"].shape[0], 1)

        logits, next_mem = m._apply_k4_heads_step(
            torch.randn(2, 1, 4, 16),
            torch.tensor([[1], [2]]),
            aux[:, :1],
            cache,
            step_idx=0,
            stream_dim=16,
            cand_k4_perm=blocks.build_cand_k4_perm_table(16),
            cand_target_k4_perm=torch.tensor(
                [[0, 1, 2, 3], [2, 1, 0, 3], [0, 3, 2, 1], [2, 3, 0, 1]],
                dtype=torch.long,
            ),
            k4_cls_table=torch.arange(256, dtype=torch.long)
            .unsqueeze(0)
            .expand(4, 256),
            head=m.k4_head,
            motif_cand_feats=torch.randn(2, 3, 16),
            motif_cand_targets=torch.randint(0, 256, (2, 3, 4)),
            motif_cand_valid=torch.ones(2, 3, dtype=torch.bool),
        )
        self.assertEqual(logits.shape, (2, 1, 256))
        self.assertIsNotNone(next_mem)
        logits_notgt, _ = m._apply_k4_heads_step(
            torch.randn(2, 1, 4, 16),
            torch.tensor([[1], [2]]),
            aux[:, :1],
            cache,
            step_idx=0,
            stream_dim=16,
            cand_k4_perm=blocks.build_cand_k4_perm_table(16),
            cand_target_k4_perm=torch.tensor(
                [[0, 1, 2, 3], [2, 1, 0, 3], [0, 3, 2, 1], [2, 3, 0, 1]],
                dtype=torch.long,
            ),
            k4_cls_table=torch.arange(256, dtype=torch.long)
            .unsqueeze(0)
            .expand(4, 256),
            head=m.k4_head,
            motif_cand_feats=torch.randn(2, 3, 16),
            motif_cand_targets=None,
            motif_cand_valid=None,
        )
        self.assertEqual(logits_notgt.shape, (2, 1, 256))


if __name__ == "__main__":
    unittest.main()
