from __future__ import annotations

import unittest
from typing import cast

import torch

from stepcovnet.stage1.models.families import base_model


class BaseModelTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in base_model.__all__))
        for sym in base_model.__all__:
            self.assertTrue(hasattr(base_model, sym), sym)

    def test_base_contract_helpers(self) -> None:
        self.assertTrue(
            callable(base_model.BaseStage1PlacementModel.build_self_cond_draft_probs)
        )
        logits = torch.randn(1, 2, 48)
        inputs = {
            "audio": torch.randn(1, 2, 8, 8),
            "beat_mask": torch.ones(1, 2),
        }
        draft, _ = base_model.BaseStage1PlacementModel.build_self_cond_draft_probs(
            logits, inputs, dropout_p=0.0, mask_top_ratio=0.0
        )
        self.assertEqual(tuple(draft.shape), (1, 2, 48))

    def test_eval_self_cond_forward_reuses_audio_prefix_once(self) -> None:
        from stepcovnet.stage1 import constants
        from stepcovnet.stage1.models import families as arch_families

        torch.manual_seed(11)
        model = cast(
            arch_families.Stage1DeltaConformer,
            arch_families.build_arch_model(
                arch_families.ARCH_DELTANET_CONFORMER,
                d_model=16,
                n_heads=2,
                n_layers=2,
                cnn_hidden=4,
                dropout_rate=0.0,
                drop_path_rate=0.0,
                cond_dim=8,
                d_skip=8,
                conformer_interval=2,
                gla_chunk_size=4,
                feature_dim=16,
                self_cond_prob=1.0,
                self_cond_dropout=0.0,
                use_audio_context=False,
            ),
        )
        with torch.no_grad():
            assert model.draft_proj is not None
            model.draft_proj.weight.normal_(0.0, 0.2)
        model.eval()
        inputs = {
            "audio": torch.randn(1, 8, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[8.0]]),
            "beat_mask": torch.ones(1, 8, dtype=torch.bool),
        }
        with torch.no_grad():
            pref_ref = model.encode_audio_prefix(inputs)
            logits_ref, _ = model.forward_from_audio_prefix(
                pref_ref, bpm=inputs["bpm"], difficulty=inputs["difficulty"]
            )

        calls = 0
        orig_encode = model.encode_audio_prefix

        def _counting_encode(
            inp: dict[str, torch.Tensor],
        ) -> dict[str, torch.Tensor | None]:
            nonlocal calls
            calls += 1
            return orig_encode(inp)

        model.encode_audio_prefix = _counting_encode  # type: ignore[method-assign]
        with torch.no_grad():
            logits_eval, _ = model.forward_with_aux(inputs)
        self.assertEqual(calls, 1)
        self.assertTrue(torch.allclose(logits_eval, logits_ref, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
