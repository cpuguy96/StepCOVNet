from __future__ import annotations

import types
import unittest

import numpy as np
import torch
from torch import nn

from stepcovnet.stage2.evaluation import freerun_state


class _FakeSeqModel(nn.Module):
    """Minimal sequence model stub tracking biaudio batch chunk sizes."""

    def __init__(self) -> None:
        super().__init__()
        self.seen_batches: list[int] = []

    def encode_audio_context(
        self,
        aud_t: torch.Tensor,
        aux_pad_t: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        del aux_pad_t, valid_mask
        return aud_t.mean(dim=2), None

    def encode_biaudio_context(
        self,
        aux_pad_t: torch.Tensor,
        *,
        audio_ctx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.seen_batches.append(int(aux_pad_t.shape[0]))
        out = aux_pad_t * 2.0
        if audio_ctx is not None:
            out = out + audio_ctx[:, :, : out.shape[-1]]
        if valid_mask is not None:
            out = out * valid_mask.unsqueeze(-1).to(out.dtype)
        return out


class BiaudioChunkPrefillTest(unittest.TestCase):
    """Verify biaudio prefill chunks along batch on long CUDA superbatches."""

    def test_biaudio_chunking_matches_unchunked_and_caps_batch_size(self) -> None:
        rng = np.random.default_rng(19)
        n_steps = 1024
        ds = types.SimpleNamespace(audio_feature_type="mert", aux_dim=4)
        mc = types.SimpleNamespace(use_biaudio_encoder=True)
        states = [
            types.SimpleNamespace(
                n_steps=n_steps - i,
                aux_base=rng.standard_normal((n_steps - i, 4)).astype(np.float32),
                step_audio_full=rng.standard_normal((n_steps - i, 3, 8)).astype(
                    np.float32
                ),
            )
            for i in range(6)
        ]
        ref_model = _FakeSeqModel()
        ref_aud, ref_bi, _, _ = freerun_state.precompute_seq_audio_and_biaudio(
            ref_model,
            states,  # type: ignore[arg-type]
            ds,  # type: ignore[arg-type]
            mc,  # type: ignore[arg-type]
            device=torch.device("cpu"),
            amp_dtype=None,
            use_step_audio=True,
        )
        self.assertEqual(ref_model.seen_batches, [6])
        assert ref_bi is not None and ref_aud is not None

        chunk_model = _FakeSeqModel()
        _, bi_chunked, _, _ = freerun_state.precompute_seq_audio_and_biaudio(
            chunk_model,
            states,  # type: ignore[arg-type]
            ds,  # type: ignore[arg-type]
            mc,  # type: ignore[arg-type]
            device=torch.device("cpu"),
            amp_dtype=None,
            use_step_audio=True,
            biaudio_chunk_size=4,
        )
        self.assertEqual(chunk_model.seen_batches, [4, 2])
        assert bi_chunked is not None
        torch.testing.assert_close(bi_chunked, ref_bi)


if __name__ == "__main__":
    unittest.main()
