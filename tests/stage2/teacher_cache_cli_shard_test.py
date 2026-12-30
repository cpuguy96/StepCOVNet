from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest
import zipfile
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import (
    constants,
    models,
    teacher_cache_cli,
)
from tests.stage2._cache_teacher_helpers import _make_experiment
from tests.stage2.selection_test import (
    _SMALL_MERT_DIM,
    _write_synthetic_selection_dataset,
)


class TeacherCacheCliShardTest(unittest.TestCase):
    """Tests for resumable --shard_output_dir provenance, integrity, and guards."""

    def test_shard_output_dir_resume_provenance_and_validation(self) -> None:
        with self.assertRaises(SystemExit):
            teacher_cache_cli.main(
                [
                    "--merge_shards",
                    "s.npz",
                    "--shard_output_dir",
                    "d",
                    "--output",
                    "out.npz",
                ]
            )
        with self.assertRaises(SystemExit):
            teacher_cache_cli.main(
                [
                    "--checkpoints",
                    "a.pt",
                    "--blend_mode",
                    "logits",
                    "--shard_output_dir",
                    "d",
                    "--output",
                    "out.npz",
                ]
            )

        torch.manual_seed(606)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            exp = _make_experiment(idx_path, root, constants.MODEL_TYPE_DDC, ctx=8)
            ckpt1 = root / "m1.pt"
            ckpt2 = root / "m2.pt"
            cfg_p = root / "ds.json"
            exp.to_json(cfg_p)
            models.save_selection_checkpoint(
                models.build_selection_model(exp), exp, ckpt1
            )
            models.save_selection_checkpoint(
                models.build_selection_model(exp), exp, ckpt2
            )
            shard_dir = root / "shards"
            out_sharded = root / "sharded_merged.npz"
            out_json = root / "sharded_merged.json"
            base_argv = [
                "--checkpoints",
                str(ckpt1),
                str(ckpt2),
                "--weights",
                "0.6",
                "0.4",
                "--split",
                "val",
                "--dataset_config",
                str(cfg_p),
                "--top_k",
                "32",
                "--device",
                "cpu",
                "--no_amp",
                "--shard_output_dir",
                str(shard_dir),
            ]
            argv = [
                *base_argv,
                "--output",
                str(out_sharded),
                "--output_json",
                str(out_json),
            ]

            # Upfront validation errors run BEFORE calling cache_selection_teacher_logits.
            with mock.patch.object(
                teacher_cache_cli,
                "cache_selection_teacher_logits",
                side_effect=AssertionError("must fail before caching shards"),
                autospec=True,
            ):
                with self.assertRaisesRegex(ValueError, "top_k"):
                    teacher_cache_cli.main([*argv, "--top_k", "0"])
                with self.assertRaisesRegex(ValueError, "temperature"):
                    teacher_cache_cli.main([*argv, "--temperature", "nan"])
                with self.assertRaisesRegex(ValueError, "collide"):
                    teacher_cache_cli.main(
                        [*base_argv, "--output", str(shard_dir / "shard_0.npz")]
                    )
                with self.assertRaisesRegex(ValueError, "collide"):
                    teacher_cache_cli.main(
                        [*base_argv, "--output", str(shard_dir / "shard_0.json")]
                    )
                with self.assertRaisesRegex(ValueError, "collide"):
                    teacher_cache_cli.main(
                        [
                            *base_argv,
                            "--output",
                            str(out_sharded),
                            "--output_json",
                            str(shard_dir / "shard_0.json"),
                        ]
                    )
                with self.assertRaises(FileNotFoundError):
                    teacher_cache_cli.main(
                        [
                            "--checkpoints",
                            str(ckpt1),
                            str(root / "missing.pt"),
                            "--split",
                            "val",
                            "--device",
                            "cpu",
                            "--shard_output_dir",
                            str(shard_dir),
                            "--output",
                            str(out_sharded),
                        ]
                    )

            # First run computes both shards + sidecars and preserves ckpt provenance.
            self.assertEqual(teacher_cache_cli.main(argv), 0)
            s0 = shard_dir / "shard_0.npz"
            s1 = shard_dir / "shard_1.npz"
            sc0 = shard_dir / "shard_0.json"
            sc1 = shard_dir / "shard_1.json"
            self.assertTrue(s0.is_file() and s1.is_file())
            self.assertTrue(sc0.is_file() and sc1.is_file())
            rep1 = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(rep1["shard_paths"]), 2)
            self.assertEqual(rep1["checkpoints"], [str(ckpt1), str(ckpt2)])
            np.testing.assert_allclose(rep1["weights"], [0.6, 0.4], atol=1e-6)

            # Second run skips both valid shards AND supports merging into .pt.
            with mock.patch.object(
                teacher_cache_cli,
                "cache_selection_teacher_logits",
                side_effect=AssertionError("valid shards must be skipped on resume"),
                autospec=True,
            ):
                self.assertEqual(teacher_cache_cli.main(argv), 0)
                out_pt = root / "sharded_merged.pt"
                self.assertEqual(
                    teacher_cache_cli.main(
                        [
                            *base_argv,
                            "--output",
                            str(out_pt),
                            "--output_json",
                            str(out_json),
                        ]
                    ),
                    0,
                )
                self.assertTrue(out_pt.is_file())

            # Helper checks for provenance, sidecar cross-checks, CRC, and metadata.
            sc1_data = json.loads(sc1.read_text(encoding="utf-8"))
            prov1 = sc1_data["provenance"]
            self.assertTrue(
                teacher_cache_cli._is_resumable_teacher_shard(s1, sc1, prov1)
            )
            bad_prov_sc = root / "bad_prov.json"
            bad_prov_sc.write_text("{not json", encoding="utf-8")
            self.assertFalse(
                teacher_cache_cli._is_resumable_teacher_shard(s1, bad_prov_sc, prov1)
            )
            for sc_override in (
                {"checkpoints": "oops"},
                {"weights": [0.5, 0.5]},
                {"split": "train"},
                {"k4_tta": True},
                {"blend_mode": "logits"},
                {"top_k": 16},
                {"temperature": 2.0},
                {"bytes": 1},
                {"n_charts": 999},
                {"keys_sha256": "deadbeef"},
            ):
                bad_sc = root / "bad_sc.json"
                bad_sc.write_text(
                    json.dumps({**sc1_data, **sc_override}), encoding="utf-8"
                )
                self.assertFalse(
                    teacher_cache_cli._is_resumable_teacher_shard(s1, bad_sc, prov1),
                    f"expected rejection for sidecar override {sc_override}",
                )
            with mock.patch.object(
                zipfile.ZipFile, "testzip", return_value="prob_0.npy", autospec=True
            ):
                self.assertFalse(
                    teacher_cache_cli._is_resumable_teacher_shard(s1, sc1, prov1)
                )
            # Sparse top_k, non-256 n_classes (even if top_k==n_classes), wrong temp/mode,
            # empty keys, and unparseable meta["top_k"] must all be rejected.
            for bad_meta in (
                {"top_k": 16},
                {"n_classes": 16, "top_k": 16},
                {"temperature": 2.0},
                {"blend_mode": "logits"},
                {"keys": []},
                {"temperature": "not-a-float"},
            ):
                with np.load(s1, allow_pickle=False) as arc:
                    base_m = json.loads(str(arc["__meta__"].item()))
                    new_m = {**base_m, **bad_meta}
                    bad_npz = root / "bad_meta.npz"
                    np.savez(
                        bad_npz,
                        __meta__=np.array(json.dumps(new_m)),
                        **{k: arc[k] for k in arc.files if k != "__meta__"},
                    )
                self.assertFalse(
                    teacher_cache_cli._is_resumable_teacher_shard(bad_npz, sc1, prov1),
                    f"expected rejection for meta override {bad_meta}",
                )

            # Corrupt shard_1 -> only shard_1 is recomputed.
            s1.write_bytes(b"corrupt")
            orig_cache = teacher_cache_cli.cache_selection_teacher_logits
            recomputed: list[str] = []

            def _spy_cache(ckpts, *args, **kwargs):
                recomputed.extend(str(c) for c in ckpts)
                return orig_cache(ckpts, *args, **kwargs)

            with mock.patch.object(
                teacher_cache_cli,
                "cache_selection_teacher_logits",
                side_effect=_spy_cache,
                autospec=True,
            ):
                self.assertEqual(teacher_cache_cli.main(argv), 0)
            self.assertEqual(recomputed, [str(ckpt2)])

            # Missing sidecar, changed mtime, changed dataset_config sha256, k4_tta,
            # and max_charts each invalidate resume cleanly.
            sc1.unlink()
            recomputed.clear()
            with mock.patch.object(
                teacher_cache_cli,
                "cache_selection_teacher_logits",
                side_effect=_spy_cache,
                autospec=True,
            ):
                self.assertEqual(teacher_cache_cli.main(argv), 0)
            self.assertEqual(recomputed, [str(ckpt2)])

            st2 = ckpt2.stat()
            os.utime(ckpt2, ns=(st2.st_atime_ns, st2.st_mtime_ns + 1_000_000))
            recomputed.clear()
            with mock.patch.object(
                teacher_cache_cli,
                "cache_selection_teacher_logits",
                side_effect=_spy_cache,
                autospec=True,
            ):
                self.assertEqual(teacher_cache_cli.main(argv), 0)
            self.assertEqual(recomputed, [str(ckpt2)])

            cfg_p.write_text(cfg_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            recomputed.clear()
            with mock.patch.object(
                teacher_cache_cli,
                "cache_selection_teacher_logits",
                side_effect=_spy_cache,
                autospec=True,
            ):
                self.assertEqual(teacher_cache_cli.main(argv), 0)
            self.assertEqual(recomputed, [str(ckpt1), str(ckpt2)])

            recomputed.clear()
            with mock.patch.object(
                teacher_cache_cli,
                "cache_selection_teacher_logits",
                side_effect=_spy_cache,
                autospec=True,
            ):
                self.assertEqual(teacher_cache_cli.main([*argv, "--k4_tta"]), 0)
            self.assertEqual(recomputed, [str(ckpt1), str(ckpt2)])

            recomputed.clear()
            with mock.patch.object(
                teacher_cache_cli,
                "cache_selection_teacher_logits",
                side_effect=_spy_cache,
                autospec=True,
            ):
                self.assertEqual(
                    teacher_cache_cli.main([*argv, "--k4_tta", "--max_charts", "1"]), 0
                )
            self.assertEqual(recomputed, [str(ckpt1), str(ckpt2)])

            no_cfg_argv = [
                "--checkpoints",
                str(ckpt1),
                "--split",
                "val",
                "--top_k",
                "32",
                "--device",
                "cpu",
                "--no_amp",
                "--shard_output_dir",
                str(root / "shards_nocfg"),
                "--output",
                str(root / "nocfg.npz"),
            ]
            self.assertEqual(teacher_cache_cli.main(no_cfg_argv), 0)

    def test_shard_output_dir_batches_missing_ckpts_and_partial_resume(self) -> None:
        torch.manual_seed(707)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            exp = _make_experiment(idx_path, root, constants.MODEL_TYPE_DDC, ctx=8)
            ckpts = [root / f"m{i}.pt" for i in range(3)]
            cfg_p = root / "ds.json"
            exp.to_json(cfg_p)
            for ckpt_p in ckpts:
                models.save_selection_checkpoint(
                    models.build_selection_model(exp), exp, ckpt_p
                )

            # Reference non-sharded 3-model ensemble bundle for bit-exact parity check.
            out_ref = root / "ref.npz"
            teacher_cache_cli.cache_selection_teacher_logits(
                [str(p) for p in ckpts],
                out_ref,
                weights=[0.5, 0.3, 0.2],
                blend_mode="probs",
                split="val",
                dataset_config_path=str(cfg_p),
                top_k=constants.N_ARROW_CLASSES,
                temperature=1.0,
                device="cpu",
                use_amp=False,
            )

            shard_dir = root / "shards3"
            out_sharded = root / "sharded3.npz"
            out_json = root / "sharded3.json"
            argv = [
                "--checkpoints",
                *[str(p) for p in ckpts],
                "--weights",
                "0.5",
                "0.3",
                "0.2",
                "--split",
                "val",
                "--dataset_config",
                str(cfg_p),
                "--top_k",
                str(constants.N_ARROW_CLASSES),
                "--device",
                "cpu",
                "--no_amp",
                "--shard_output_dir",
                str(shard_dir),
                "--output",
                str(out_sharded),
                "--output_json",
                str(out_json),
            ]
            orig_cache = teacher_cache_cli.cache_selection_teacher_logits
            calls: list[dict[str, object]] = []

            def _spy_cache(in_ckpts, *args, **kwargs):
                calls.append(
                    {
                        "ckpts": [str(c) for c in in_ckpts],
                        "shard_output_paths": [
                            str(p) for p in kwargs.get("shard_output_paths", ())
                        ],
                        "has_cb": callable(kwargs.get("on_shard_written")),
                    }
                )
                return orig_cache(in_ckpts, *args, **kwargs)

            with mock.patch.object(
                teacher_cache_cli,
                "cache_selection_teacher_logits",
                side_effect=_spy_cache,
                autospec=True,
            ):
                self.assertEqual(teacher_cache_cli.main(argv), 0)

            # Single batched call receives ALL 3 missing checkpoints + shard paths + callback.
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["ckpts"], [str(p) for p in ckpts])
            self.assertEqual(
                calls[0]["shard_output_paths"],
                [str(shard_dir / f"shard_{i}.npz") for i in range(3)],
            )
            self.assertTrue(calls[0]["has_cb"])

            # Sidecars written atomically by callback include full single-model fields.
            for i, ckpt_p in enumerate(ckpts):
                sc_p = shard_dir / f"shard_{i}.json"
                s_p = shard_dir / f"shard_{i}.npz"
                sc = json.loads(sc_p.read_text(encoding="utf-8"))
                self.assertEqual(sc["checkpoints"], [str(ckpt_p)])
                self.assertEqual(sc["weights"], [1.0])
                self.assertIn("teacher_micro", sc)
                self.assertIn("source_manifests", sc)
                self.assertEqual(sc["bytes"], s_p.stat().st_size)
                self.assertTrue(
                    teacher_cache_cli._is_resumable_teacher_shard(
                        s_p, sc_p, sc["provenance"]
                    )
                )

            # Merged output matches non-sharded reference (fp16 roundtrip exact/tight).
            with (
                np.load(out_ref, allow_pickle=False) as d_ref,
                np.load(out_sharded, allow_pickle=False) as d_sh,
            ):
                self.assertEqual(sorted(d_ref.files), sorted(d_sh.files))
                for name in d_ref.files:
                    if name == "__meta__":
                        self.assertEqual(
                            json.loads(str(d_ref[name].item()))["keys"],
                            json.loads(str(d_sh[name].item()))["keys"],
                        )
                    else:
                        np.testing.assert_allclose(
                            d_sh[name].astype(np.float32),
                            d_ref[name].astype(np.float32),
                            atol=2e-3,
                            rtol=0.0,
                        )

            # Second run skips all 3 shards without calling cache_selection_teacher_logits.
            with mock.patch.object(
                teacher_cache_cli,
                "cache_selection_teacher_logits",
                side_effect=AssertionError("all 3 shards must be skipped on resume"),
                autospec=True,
            ):
                self.assertEqual(teacher_cache_cli.main(argv), 0)

            # Partial resume: keep shard 0 valid, remove shards 1+2 -> ONE batched call for [1, 2].
            (shard_dir / "shard_1.npz").unlink()
            (shard_dir / "shard_2.json").unlink()
            calls.clear()
            with mock.patch.object(
                teacher_cache_cli,
                "cache_selection_teacher_logits",
                side_effect=_spy_cache,
                autospec=True,
            ):
                self.assertEqual(teacher_cache_cli.main(argv), 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["ckpts"], [str(ckpts[1]), str(ckpts[2])])
            self.assertEqual(
                calls[0]["shard_output_paths"],
                [str(shard_dir / "shard_1.npz"), str(shard_dir / "shard_2.npz")],
            )
