from __future__ import annotations

import unittest

import torch
from torch import nn

from stepcovnet.stage2.models import seq_base
from stepcovnet.stage2.models.baselines import ddcl_branches, itgpt_audio, itgpt_blocks


class _TinyConcreteSeqModel(seq_base._BaseSeqSelectionModel):
    def __init__(self) -> None:
        super().__init__()
        self.has_audio = True
        self._slice_audio_aux = True
        self.register_buffer("audio_aux_idx", torch.tensor([0, 1]), persistent=False)
        self.register_buffer("bag_table", torch.zeros(258, 17), persistent=False)
        self.step_aux_enc = itgpt_blocks._BucketedAuxEncoder(4, 16, 0.0)
        self.step_emb = nn.Embedding(258, 16)
        self.bag_proj = nn.Linear(17, 16)
        self.step_pos = nn.Parameter(torch.zeros(1, 8, 16))
        self.tok_ln = nn.LayerNorm(16)
        self.tok_drop = nn.Dropout(0.0)
        self.final_norm = nn.LayerNorm(16)
        self.aux_head_skip = nn.Linear(4, 16)
        self.heads = nn.ModuleList([nn.Linear(16, 256), nn.Linear(16, 256)])
        self.motif_v3_head = None
        self.causal_song_memory_head = None
        self.audio_encoder = itgpt_audio.ItgptSelectionAudioEncoder(
            audio_feature_type="mert",
            d_model=16,
            audio_radius=2,
            cnn_hidden=8,
            n_heads=2,
            dropout=0.0,
            audio_dropout=0.0,
            use_rvq=False,
            mert_dim=8,
        )
        self.audio_drop = nn.Dropout(0.0)
        self.kv_ln = nn.LayerNorm(16)
        self.kv_drop = nn.Dropout(0.0)
        self.audio_aux_enc = itgpt_blocks._BucketedAuxEncoder(2, 16, 0.0)
        self.audio_pos = nn.Parameter(torch.zeros(1, 8, 16))
        self.audio_layers = nn.ModuleList(
            [
                itgpt_blocks._FiLMTransformerBlock(
                    16, 2, 0.0, is_causal=False, max_len=16
                )
            ]
        )
        self.biaudio_encoder = ddcl_branches.BidirectionalAudioRhythmEncoder(
            audio_aux_dim=2,
            d_model=16,
            n_heads=2,
            n_layers=1,
            dropout=0.0,
            context_len=8,
        )
        self.biaudio_proj = nn.Linear(16, 16)
        self.biaudio_gate = nn.Parameter(torch.tensor(0.5))
        self.biaudio_drop = nn.Dropout(0.0)
        self.aligned_audio_norm = nn.LayerNorm(16)
        self.aligned_audio_proj = nn.Linear(16, 16)
        self.aligned_audio_gate = nn.Parameter(torch.tensor(0.5))
        self.aligned_audio_drop = nn.Dropout(0.0)

    def _run_seq_layers(
        self,
        h: torch.Tensor,
        *,
        seq_len: int,
        step_aux_emb: torch.Tensor,
        aux: torch.Tensor,
        audio_ctx: torch.Tensor | None,
        biaudio_ctx: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        audio_valid_mask: torch.Tensor | None,
        rdrop_dedup_audio: bool,
    ) -> torch.Tensor:
        return h


class SelectionModelsSeqBaseTest(unittest.TestCase):
    def test_base_seq_encode_audio_biaudio_and_forward_with_future_heads(self) -> None:
        torch.manual_seed(7)
        m = _TinyConcreteSeqModel()
        m.eval()
        bs, seq_len = 2, 10
        prev_tokens = torch.randint(0, 256, (bs, seq_len))
        aux = torch.rand(bs, seq_len, 4)
        step_audio = torch.randn(bs, seq_len, 5, 8)
        valid_mask = torch.ones(bs, seq_len, dtype=torch.bool)
        valid_mask[0, -2:] = False

        # Length > context_len=8 exercises positional interpolation in _slice_audio_pos.
        out = m(
            prev_tokens,
            aux,
            step_audio=step_audio,
            valid_mask=valid_mask,
            return_future=True,
            tok_drop_p=0.1,
        )
        self.assertEqual(out["logits"].shape, (bs, seq_len, 256))
        self.assertEqual(len(out["future_logits"]), 1)
        self.assertEqual(out["future_logits"][0].shape, (bs, seq_len, 256))

        # All-valid long batch + zero-length row + encode_biaudio_context with step_audio.
        all_valid = torch.ones(bs, seq_len, dtype=torch.bool)
        pos_all = m._slice_audio_pos(
            m.audio_pos, seq_len, all_valid, dtype=torch.float32
        )
        self.assertEqual(pos_all.shape, (1, seq_len, 16))
        one_empty = torch.zeros(bs, seq_len, dtype=torch.bool)
        one_empty[0, :3] = True
        pos_emp = m._slice_audio_pos(
            m.audio_pos, seq_len, one_empty, dtype=torch.float32
        )
        self.assertEqual(pos_emp.shape, (bs, seq_len, 16))
        bi_from_audio = m.encode_biaudio_context(
            aux, step_audio=step_audio, valid_mask=all_valid
        )
        self.assertEqual(bi_from_audio.shape, (bs, seq_len, 16))


if __name__ == "__main__":
    unittest.main()
