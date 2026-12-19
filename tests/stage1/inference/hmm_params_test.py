from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage1 import beat_hmm, constants
from stepcovnet.stage1 import inference as onset_models
from stepcovnet.stage1.inference import hmm_params
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.trainers import checkpoints


def _make_sample_hmm(k_states: int = 4) -> hmm_params.BeatHmmParams:
    vocab = np.zeros((k_states, constants.N_SLOTS), dtype=np.float64)
    vocab[1, 0] = 1.0
    vocab[2, 24] = 1.0
    vocab[3, 12] = 1.0
    log_uni = np.log(np.full((k_states,), 1.0 / float(k_states), dtype=np.float64))
    log_trans = np.log(
        np.full((k_states, k_states), 1.0 / float(k_states), dtype=np.float64)
    )
    return vocab, log_uni, log_trans


def _build_tiny_itgpt() -> torch.nn.Module:
    return models.build_itgpt_placement_model(
        d_model=16,
        n_heads=2,
        n_enc_layers=1,
        cnn_hidden=8,
        dropout_rate=0.0,
        max_beats=16,
        feature_dim=8,
    )


class HmmParamsTest(unittest.TestCase):
    def setUp(self) -> None:
        hmm_params.clear_beat_hmm_params_cache()

    def tearDown(self) -> None:
        hmm_params.clear_beat_hmm_params_cache()

    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in hmm_params.__all__))
        for sym in hmm_params.__all__:
            self.assertTrue(hasattr(hmm_params, sym), sym)

    def test_checkpoint_roundtrip_embeds_and_resolves_without_dataset(self) -> None:
        sample = _make_sample_hmm()
        model = _build_tiny_itgpt()
        model.beat_hmm_params = sample  # type: ignore[attr-defined]
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "best_slot_f1.pt"
            checkpoints.save_checkpoint(model, ckpt)
            loaded = onset_models.load_onset_model_auto(ckpt, device="cpu")
            attached = getattr(loaded, "beat_hmm_params", None)
            self.assertIsNotNone(attached)
            assert attached is not None
            np.testing.assert_allclose(attached[0], sample[0])
            np.testing.assert_allclose(attached[1], sample[1])
            np.testing.assert_allclose(attached[2], sample[2])

            with mock.patch.object(
                beat_hmm,
                "mine_transitions_for_split",
                side_effect=AssertionError("must not read training data"),
                autospec=True,
            ):
                resolved = hmm_params.resolve_stage1_beat_hmm_params(
                    loaded,
                    s1_beat_hmm_alpha=0.2,
                    checkpoint_paths=(ckpt,),
                )
            self.assertIsNotNone(resolved)
            assert resolved is not None
            np.testing.assert_allclose(resolved[1], sample[1])

    def test_legacy_checkpoint_disk_cache_and_missing_corpus_graceful_fallback(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ckpt = root / "legacy" / "best_slot_f1.pt"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            checkpoints.save_checkpoint(_build_tiny_itgpt(), ckpt)
            (ckpt.parent / "config.json").write_text(
                json.dumps(
                    {
                        "dataset": {
                            "training_index_path": str(root / "missing_index.json"),
                            "max_beats": 64,
                        }
                    }
                ),
                encoding="utf-8",
            )
            loaded = onset_models.load_onset_model_auto(ckpt, device="cpu")
            self.assertIsNone(getattr(loaded, "beat_hmm_params", None))

            cache_dir = root / "hmm_disk_cache"
            sample = _make_sample_hmm()
            ds_cfg = hmm_params.resolve_stage1_dataset_config(
                loaded, checkpoint_paths=(ckpt,)
            )
            assert ds_cfg is not None
            cache_key = hmm_params._build_cache_key(ds_cfg, None)

            with mock.patch.dict(
                os.environ, {"STEPCOVNET_BEAT_HMM_CACHE_DIR": str(cache_dir)}
            ):
                # 1. Missing training corpus gracefully warns and returns None instead of raising.
                resolved_missing = hmm_params.resolve_stage1_beat_hmm_params(
                    loaded,
                    s1_beat_hmm_alpha=0.2,
                    checkpoint_paths=(ckpt,),
                )
                self.assertIsNone(resolved_missing)

                # 2. Disk .npz cache survives clear_beat_hmm_params_cache() and succeeds
                # even though missing_index.json does not exist.
                hmm_params._save_disk_cache(cache_key, sample)
                hmm_params.clear_beat_hmm_params_cache()
                resolved_disk = hmm_params.resolve_stage1_beat_hmm_params(
                    loaded,
                    s1_beat_hmm_alpha=0.2,
                    checkpoint_paths=(ckpt,),
                )
                self.assertIsNotNone(resolved_disk)
                assert resolved_disk is not None
                np.testing.assert_allclose(resolved_disk[2], sample[2])

    def test_embed_in_existing_checkpoint_preserves_state_dict(self) -> None:
        sample = _make_sample_hmm()
        orig_model = _build_tiny_itgpt()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "legacy.pt"
            checkpoints.save_checkpoint(orig_model, ckpt)
            before_state = {
                k: v.clone()
                for k, v in torch.load(ckpt, map_location="cpu", weights_only=False)[
                    "state_dict"
                ].items()
            }

            changed = hmm_params.embed_beat_hmm_params_in_checkpoint(
                ckpt, params=sample
            )
            self.assertTrue(changed)
            changed_again = hmm_params.embed_beat_hmm_params_in_checkpoint(
                ckpt, params=sample
            )
            self.assertFalse(changed_again)

            after_payload = torch.load(ckpt, map_location="cpu", weights_only=False)
            for key, before_t in before_state.items():
                self.assertTrue(torch.equal(after_payload["state_dict"][key], before_t))

            reloaded = onset_models.load_onset_model_auto(ckpt, device="cpu")
            attached = getattr(reloaded, "beat_hmm_params", None)
            self.assertIsNotNone(attached)
            assert attached is not None
            np.testing.assert_allclose(attached[0], sample[0])
            np.testing.assert_allclose(attached[1], sample[1])
            np.testing.assert_allclose(attached[2], sample[2])


if __name__ == "__main__":
    unittest.main()
