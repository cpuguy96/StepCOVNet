from __future__ import annotations

import json
import os
import pathlib
import tempfile
import types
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

    def test_hmm_params_wrapper_cache_env_and_fallback_branches(self) -> None:
        from stepcovnet.stage1 import config as s1_config
        from stepcovnet.stage1 import inference as s1_onset_models

        sample = _make_sample_hmm()
        # s1_beat_hmm_alpha <= 0 is a no-op returning explicit_params
        self.assertIs(
            hmm_params.resolve_stage1_beat_hmm_params(
                object(), s1_beat_hmm_alpha=0.0, explicit_params=sample
            ),
            sample,
        )
        # explicit_params returned directly when alpha > 0
        self.assertIs(
            hmm_params.resolve_stage1_beat_hmm_params(
                object(), s1_beat_hmm_alpha=0.5, explicit_params=sample
            ),
            sample,
        )
        # Empty wrapper returns None for dataset config and vocab patterns
        empty_wrap = s1_onset_models.OnsetEnsembleModelWrapper(
            models=(), weights=(), checkpoint_paths=()
        )
        self.assertIsNone(hmm_params.resolve_stage1_dataset_config(empty_wrap))
        self.assertIsNone(hmm_params.resolve_stage1_vocab_patterns(empty_wrap))
        self.assertIsNone(
            hmm_params.resolve_stage1_beat_hmm_params(empty_wrap, s1_beat_hmm_alpha=0.5)
        )
        # attach_stage1_beat_hmm_params(None) and wrapper attachment
        self.assertIs(
            hmm_params.attach_stage1_beat_hmm_params(empty_wrap, None), empty_wrap
        )
        attached_w = hmm_params.attach_stage1_beat_hmm_params(empty_wrap, sample)
        self.assertIs(attached_w.beat_hmm_params, sample)
        self.assertIs(
            hmm_params.attach_stage1_beat_hmm_params(attached_w, sample), attached_w
        )
        # Wrapper carrying attached params on itself or member
        self.assertIs(
            hmm_params.resolve_stage1_beat_hmm_params(
                attached_w, s1_beat_hmm_alpha=0.5
            ),
            sample,
        )
        member_with_p = types.SimpleNamespace(
            beat_hmm_params=sample, dataset_config=None
        )
        wrap_m = s1_onset_models.OnsetEnsembleModelWrapper(
            models=(member_with_p,), weights=(1.0,), checkpoint_paths=()
        )
        self.assertIs(
            hmm_params.resolve_stage1_beat_hmm_params(wrap_m, s1_beat_hmm_alpha=0.5),
            sample,
        )
        # dataset_config directly as dataclass & mapping, soup_sources, numpy/zero vocab
        ds_cfg = s1_config.ItgptDatasetConfig(training_index_path="idx.json")
        obj_dc = types.SimpleNamespace(dataset_config=ds_cfg)
        self.assertIs(hmm_params.resolve_stage1_dataset_config(obj_dc), ds_cfg)
        obj_map = types.SimpleNamespace(
            dataset_config={"training_index_path": "idx.json"}
        )
        self.assertEqual(
            hmm_params.resolve_stage1_dataset_config(obj_map).training_index_path,  # type: ignore[union-attr]
            "idx.json",
        )
        obj_np_v = types.SimpleNamespace(
            beat_vocab_patterns=np.zeros((2, 48), dtype=np.float32)
        )
        self.assertIsNone(hmm_params.resolve_stage1_vocab_patterns(obj_np_v))
        nz_vocab = np.zeros((2, 48), dtype=np.float32)
        nz_vocab[1, 0] = 1.0
        obj_nz_v = types.SimpleNamespace(beat_vocab_patterns=nz_vocab)
        self.assertIsNotNone(hmm_params.resolve_stage1_vocab_patterns(obj_nz_v))
        obj_nz_t = types.SimpleNamespace(beat_vocab_patterns=torch.from_numpy(nz_vocab))
        self.assertIsNotNone(hmm_params.resolve_stage1_vocab_patterns(obj_nz_t))
        obj_z_t = types.SimpleNamespace(beat_vocab_patterns=torch.zeros((2, 48)))
        self.assertIsNone(hmm_params.resolve_stage1_vocab_patterns(obj_z_t))

        # embed_beat_hmm_params_in_checkpoint error when params unresolvable
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "unres.pt"
            checkpoints.save_checkpoint(_build_tiny_itgpt(), ckpt)
            with self.assertRaises(RuntimeError):
                hmm_params.embed_beat_hmm_params_in_checkpoint(ckpt)
            # Also test XDG_CACHE_HOME branch and corrupt disk cache via public env
            xdg = pathlib.Path(tmp) / "xdg"
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(xdg)}):
                os.environ.pop("STEPCOVNET_BEAT_HMM_CACHE_DIR", None)
                m_cfg = types.SimpleNamespace(
                    dataset_config=ds_cfg,
                    beat_vocab_patterns=nz_vocab,
                    beat_hmm_params=None,
                )
                self.assertIsNone(
                    hmm_params.resolve_stage1_beat_hmm_params(
                        m_cfg, s1_beat_hmm_alpha=0.5
                    )
                )

            # Corrupt disk cache returns None and falls through gracefully
            corrupt_dir = pathlib.Path(tmp) / "corrupt_cache"
            corrupt_dir.mkdir()
            with mock.patch.dict(
                os.environ, {"STEPCOVNET_BEAT_HMM_CACHE_DIR": str(corrupt_dir)}
            ):
                m_cfg_c = types.SimpleNamespace(
                    dataset_config=s1_config.ItgptDatasetConfig(
                        training_index_path=str(pathlib.Path(tmp) / "nope.json")
                    ),
                    beat_vocab_patterns=nz_vocab,
                    beat_hmm_params=None,
                )
                # Write a corrupt .npz matching any digest by testing save_disk_cache to a file path
                bad_dir_file = pathlib.Path(tmp) / "not_a_dir"
                bad_dir_file.write_text("x", encoding="utf-8")
                with (
                    mock.patch.dict(
                        os.environ, {"STEPCOVNET_BEAT_HMM_CACHE_DIR": str(bad_dir_file)}
                    ),
                    mock.patch.object(
                        beat_hmm,
                        "mine_transitions_for_split",
                        return_value=sample,
                        autospec=True,
                    ),
                ):
                    res_mined = hmm_params.resolve_stage1_beat_hmm_params(
                        m_cfg_c, s1_beat_hmm_alpha=0.5
                    )
                    self.assertIs(res_mined, sample)
                    # Cache hit on second call
                    self.assertIs(
                        hmm_params.resolve_stage1_beat_hmm_params(
                            m_cfg_c, s1_beat_hmm_alpha=0.5
                        ),
                        sample,
                    )

            # config_path (valid & corrupt & non-dict & missing dataset), checkpoint_path, soup_sources
            cfg_ok = pathlib.Path(tmp) / "cfg_ok.json"
            cfg_ok.write_text(
                json.dumps({"dataset": {"training_index_path": "ok.json"}}),
                encoding="utf-8",
            )
            cfg_bad = pathlib.Path(tmp) / "cfg_bad.json"
            cfg_bad.write_text("{bad", encoding="utf-8")
            cfg_list = pathlib.Path(tmp) / "cfg_list.json"
            cfg_list.write_text("[]", encoding="utf-8")
            cfg_nods = pathlib.Path(tmp) / "cfg_nods.json"
            cfg_nods.write_text('{"x": 1}', encoding="utf-8")
            for p_bad in (cfg_bad, cfg_list, cfg_nods, pathlib.Path(tmp) / "miss.json"):
                self.assertIsNone(
                    hmm_params.resolve_stage1_dataset_config(
                        types.SimpleNamespace(config_path=str(p_bad))
                    )
                )
            ds_from_cfg = hmm_params.resolve_stage1_dataset_config(
                types.SimpleNamespace(config_path=str(cfg_ok))
            )
            assert ds_from_cfg is not None
            self.assertEqual(ds_from_cfg.training_index_path, "ok.json")
            # soup_sources + ensemble checkpoint_paths
            run_sub = pathlib.Path(tmp) / "rsub"
            run_sub.mkdir()
            (run_sub / "config.json").write_text(
                json.dumps({"dataset": {"training_index_path": "soup.json"}}),
                encoding="utf-8",
            )
            wrap_ens_ckpt = s1_onset_models.OnsetEnsembleModelWrapper(
                models=(
                    types.SimpleNamespace(
                        checkpoint_path=str(pathlib.Path(tmp) / "none.pt"),
                        soup_sources=[str(run_sub / "m.pt")],
                    ),
                ),
                weights=(1.0,),
                checkpoint_paths=(str(run_sub / "m.pt"),),
            )
            ds_ens = hmm_params.resolve_stage1_dataset_config(wrap_ens_ckpt)
            assert ds_ens is not None
            self.assertEqual(ds_ens.training_index_path, "soup.json")
            # Wrapped _orig_mod vocab lookup + attach_stage1_beat_hmm_params on plain object
            inner_v = types.SimpleNamespace(beat_vocab_patterns=nz_vocab)
            outer_v = types.SimpleNamespace(_orig_mod=types.SimpleNamespace())
            self.assertIsNone(hmm_params.resolve_stage1_vocab_patterns(outer_v))
            outer_with_v = types.SimpleNamespace(
                _orig_mod=inner_v, beat_hmm_params=None
            )
            self.assertIsNotNone(hmm_params.resolve_stage1_vocab_patterns(outer_with_v))
            hmm_params.attach_stage1_beat_hmm_params(outer_with_v, sample)
            self.assertIs(outer_with_v._orig_mod.beat_hmm_params, sample)
            # existing file manifest stat tag
            self.assertNotEqual(hmm_params._manifest_stat_tag(str(cfg_ok)), "missing")
            # empty member list with _orig_mod
            self.assertIsNone(
                hmm_params.resolve_stage1_beat_hmm_params(
                    s1_onset_models.OnsetEnsembleModelWrapper(
                        models=(types.SimpleNamespace(),), weights=(1.0,)
                    ),
                    s1_beat_hmm_alpha=0.5,
                )
            )
            # disk save failure (parent is a regular file) does not raise
            with mock.patch.dict(
                os.environ, {"STEPCOVNET_BEAT_HMM_CACHE_DIR": str(bad_dir_file)}
            ):
                hmm_params._save_disk_cache(("k", "v", 0), sample)
            # Corrupt disk cache .npz file returns None (covers 65-66)
            corrupt_dir2 = pathlib.Path(tmp) / "corrupt_npz"
            corrupt_dir2.mkdir()
            with mock.patch.dict(
                os.environ, {"STEPCOVNET_BEAT_HMM_CACHE_DIR": str(corrupt_dir2)}
            ):
                ds_c = s1_config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmp) / "no_idx.json")
                )
                ck = hmm_params._build_cache_key(ds_c, None)
                bad_npz = hmm_params._disk_cache_path(ck)
                bad_npz.write_bytes(b"not a zip")
                self.assertIsNone(hmm_params._load_disk_cache(ck))
                # Real unmocked miner path with valid disk cache save covers line 366
                bad_npz.unlink()
                from stepcovnet.slot48 import datasets as ddcl_ds

                tiny_ch = ddcl_ds.DdclChart(
                    song_key="p/s",
                    difficulty="hard",
                    meter=8,
                    beat_audio=np.zeros((2, 4, 4), dtype=np.float32),
                    stream=np.zeros((2, 2), dtype=np.float32),
                    slots=np.zeros((2, 48), dtype=np.float32),
                    memlen=0,
                )
                with mock.patch.object(
                    beat_hmm.datasets,
                    "load_split_charts",
                    return_value=[tiny_ch],
                    autospec=True,
                ):
                    hmm_params.clear_beat_hmm_params_cache()
                    saved_ok = hmm_params.resolve_stage1_beat_hmm_params(
                        types.SimpleNamespace(
                            dataset_config=ds_c, beat_hmm_params=None
                        ),
                        s1_beat_hmm_alpha=0.5,
                    )
                    self.assertIsNotNone(saved_ok)
                    self.assertTrue(bad_npz.is_file())
            # Empty manifest path tag returns "" (covers 223)
            self.assertEqual(hmm_params._manifest_stat_tag(""), "")
            # Empty non-str soup_sources entry skipped (covers 174->173)
            self.assertIsNone(
                hmm_params.resolve_stage1_dataset_config(
                    types.SimpleNamespace(soup_sources=[""])
                )
            )
            # overwrite=True in embed_beat_hmm_params_in_checkpoint (covers 383->390)
            ckpt_ow = pathlib.Path(tmp) / "ow.pt"
            checkpoints.save_checkpoint(_build_tiny_itgpt(), ckpt_ow)
            self.assertTrue(
                hmm_params.embed_beat_hmm_params_in_checkpoint(
                    ckpt_ow, params=sample, overwrite=True
                )
            )


if __name__ == "__main__":
    unittest.main()
