from __future__ import annotations

import os
import pathlib
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.slot48 import placement_common as pc


class _DummyWrappedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 2)

    def model_config(self) -> dict[str, int]:
        return {"in_dim": 4, "out_dim": 2}

    def forward_logits(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.proj(inputs["x"])


class PlacementCommonTest(unittest.TestCase):
    def test_unwrap_init_device_and_to_device_batch(self) -> None:
        raw = _DummyWrappedModel()
        wrapped = nn.Module()
        wrapped._orig_mod = raw  # type: ignore[assignment]
        self.assertIs(pc.unwrap_model(wrapped), raw)
        self.assertIs(pc.unwrap_model(raw), raw)

        pc.init_xavier_uniform(raw.proj)
        self.assertTrue(torch.allclose(raw.proj.bias, torch.zeros(2)))

        cpu = torch.device("cpu")
        self.assertEqual(pc.resolve_model_device(raw, None), cpu)
        self.assertEqual(pc.resolve_model_device(nn.Identity(), None), cpu)
        self.assertEqual(pc.resolve_model_device(raw, torch.device("cpu")), cpu)

        inputs, target = pc.to_device_batch(
            {"x": np.ones((2, 4), dtype=np.float32)},
            np.zeros((2, 2), dtype=np.float32),
            cpu,
        )
        self.assertEqual(tuple(inputs["x"].shape), (2, 4))
        self.assertEqual(tuple(target.shape), (2, 2))

    def test_limit_songs_and_filter_and_sort_entries(self) -> None:
        holdout_id = next(iter(prep_constants.PERMANENT_HOLDOUT_NORMALIZED_IDS))
        entries = [
            types.SimpleNamespace(
                split="train",
                normalized_bundle="b2",
                normalized_id="s2",
                chart_index=0,
                difficulty="hard",
            ),
            types.SimpleNamespace(
                split="train",
                normalized_bundle="b1",
                normalized_id="s1",
                chart_index=0,
                difficulty="challenge",
            ),
            types.SimpleNamespace(
                split="train",
                normalized_bundle="b1",
                normalized_id="s1",
                chart_index=1,
                difficulty="edit",
            ),
            types.SimpleNamespace(
                split="train",
                normalized_bundle="b1",
                normalized_id=holdout_id,
                chart_index=0,
                difficulty="challenge",
            ),
            types.SimpleNamespace(
                split="val",
                normalized_bundle="b1",
                normalized_id="v1",
                chart_index=0,
                difficulty="challenge",
            ),
        ]
        filtered = pc.filter_and_sort_entries(
            entries,
            "train",
            exclude_difficulties=("edit",),
        )
        self.assertEqual(
            [(e.normalized_bundle, e.normalized_id) for e in filtered],
            [
                ("b1", "s1"),
                ("b2", "s2"),
            ],
        )
        limited = pc.limit_songs(
            filtered, 1, lambda e: f"{e.normalized_bundle}/{e.normalized_id}"
        )
        self.assertEqual(len(limited), 1)
        self.assertEqual(limited[0].normalized_id, "s1")

    def test_checkpoint_eval_report_and_cli_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            model = _DummyWrappedModel()
            ckpt = pc.save_checkpoint(model, root / "best.pt", extra={"epoch": 3})
            payload = pc.load_state_payload(ckpt)
            self.assertEqual(payload["epoch"], 3)
            self.assertEqual(payload["model_config"], {"in_dim": 4, "out_dim": 2})

            resolved = pc.resolve_preferred_checkpoint(root, "run_x")
            self.assertEqual(resolved, str(root / "best.pt"))

            missing_dir = root / "empty"
            missing_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                pc.resolve_preferred_checkpoint(
                    missing_dir, "run_x", require_exists=True
                )

            log_dir = pc.tensorboard_run_log_dir(str(root), "smoke")
            self.assertTrue(log_dir.is_dir())

            report_path = root / "eval.json"
            pc.write_eval_report(report_path, {"ok": True}, echo=False)
            self.assertTrue(report_path.is_file())

        train_parser = pc.build_base_train_parser("desc", precision_default="fp32")
        args = train_parser.parse_args(
            ["--config", "cfg.json", "--epochs", "12", "--fresh"]
        )
        run_cfg = types.SimpleNamespace(
            epoch=8, steps_per_epoch=10, model_output_dir="out", resume=True
        )
        pc.apply_train_cli_overrides(run_cfg, args)
        self.assertEqual(run_cfg.epoch, 12)
        self.assertFalse(run_cfg.resume)

        opt = pc.build_adam_optimizer(
            _DummyWrappedModel().parameters(), lr=1e-3, weight_decay=0.01, fused=False
        )
        self.assertIsInstance(opt, torch.optim.AdamW)

        loss = pc.eval_batch_loss(
            _DummyWrappedModel(),
            val_charts=[],
            val_steps=2,
            seed=7,
            sample_fn=lambda _charts, rng: (
                {"x": rng.normal(size=(2, 4)).astype(np.float32)},
                np.zeros((2, 2), dtype=np.float32),
            ),
            loss_fn=lambda logits, targets: torch.nn.functional.mse_loss(
                logits, targets
            ),
            device=torch.device("cpu"),
            amp_dtype=None,
        )
        self.assertGreaterEqual(loss, 0.0)

    def test_save_checkpoint_uses_pid_unique_tmp_path(self) -> None:
        seen_paths: list[pathlib.Path] = []
        orig_save = torch.save

        def _spy_save(obj: object, f: object, *args: object, **kwargs: object) -> None:
            if isinstance(f, pathlib.Path):
                seen_paths.append(f)
            orig_save(obj, f, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            model = _DummyWrappedModel()
            with mock.patch("torch.save", side_effect=_spy_save, autospec=True):
                ckpt = pc.save_checkpoint(model, root / "best_slot_f1.pt")
            self.assertTrue(ckpt.is_file())
            self.assertEqual(len(seen_paths), 1)
            self.assertIn(f".{os.getpid()}.tmp", seen_paths[0].name)
            self.assertFalse(seen_paths[0].exists())

    def test_colab_run_remote_guards_against_duplicate_launch(self) -> None:
        script_path = (
            pathlib.Path(__file__).resolve().parents[2]
            / "scripts"
            / "colab_run_remote.sh"
        )
        text = script_path.read_text(encoding="utf-8")
        self.assertIn('pid_file = run_dir / "train.pid"', text)
        self.assertIn("skipping duplicate launch", text)

    def test_filtering_data_root_splits_and_cli_options(self) -> None:
        entries = [
            types.SimpleNamespace(
                split="train",
                normalized_bundle="b1",
                normalized_id="s1",
                chart_index=0,
                difficulty="hard",
            ),
            types.SimpleNamespace(
                split="train",
                normalized_bundle="b1",
                normalized_id="s1",
                chart_index=1,
                difficulty="easy",
            ),
            types.SimpleNamespace(
                split="train",
                normalized_bundle="b2",
                normalized_id="s2",
                chart_index=0,
                difficulty="hard",
            ),
        ]
        # Duplicate song key hits seen-branch; include/exclude bundles filter cleanly.
        kept = pc.limit_songs(
            entries, 1, lambda e: f"{e.normalized_bundle}/{e.normalized_id}"
        )
        self.assertEqual(len(kept), 2)
        filtered = pc.filter_and_sort_entries(
            entries,
            "train",
            include_bundles=("b1", "b2"),
            exclude_bundles=("b2",),
        )
        self.assertEqual(len(filtered), 2)
        with mock.patch.object(
            pc.prep_constants, "PERMANENT_HOLDOUT_NORMALIZED_IDS", frozenset()
        ):
            unfiltered = pc.filter_and_sort_entries(entries, "train")
        self.assertEqual(len(unfiltered), 3)

        # resolve_data_root infers from index when data_root is blank.
        fake_ti = types.SimpleNamespace(
            load_training_index=lambda _p: "idx",
            resolve_output_dir=lambda _i, _p: pathlib.Path("/inferred"),
        )
        inferred_cfg = types.SimpleNamespace(data_root="", training_index_path="i.json")
        self.assertEqual(pc.resolve_data_root(inferred_cfg, fake_ti), "/inferred")

        # setup_train_env creates output_dir and configures CPU runtime.
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "out"
            run_cfg = types.SimpleNamespace(
                seed=7,
                model_output_dir=str(out_dir),
                callback_root_dir="",
                model_name="m",
            )
            dev, amp, scaler, resolved_out = pc.setup_train_env(run_cfg, "cpu", "fp32")
            self.assertEqual(dev.type, "cpu")
            self.assertIsNone(amp)
            self.assertIsNotNone(scaler)
            self.assertTrue(resolved_out.is_dir())
            self.assertIsNone(pc.open_summary_writer(run_cfg, lambda a, b: out_dir))
            pc.log_tb_scalars(None, 1, {"loss": 0.5})

            fake_writer = types.SimpleNamespace(
                events=[],
                flushed=0,
                add_scalar=lambda tag, val, step: fake_writer.events.append(
                    (tag, val, step)
                ),
                flush=lambda: setattr(fake_writer, "flushed", fake_writer.flushed + 1),
            )
            run_with_cb = types.SimpleNamespace(
                callback_root_dir=str(out_dir), model_name="m"
            )
            with mock.patch.object(
                pc.runtime,
                "create_summary_writer",
                return_value=fake_writer,
                autospec=True,
            ):
                writer = pc.open_summary_writer(
                    run_with_cb, lambda root, name: pathlib.Path(root) / name
                )
            pc.log_tb_scalars(writer, 2, {"loss": 0.25})
            self.assertEqual(fake_writer.events, [("loss", 0.25, 2)])
            self.assertEqual(fake_writer.flushed, 1)

            pc.write_eval_report(out_dir / "echo.json", {"x": 1}, echo=True)
            self.assertTrue((out_dir / "echo.json").is_file())

            # resolve_preferred_checkpoint options and unique fallback.
            (out_dir / "only.pt").write_bytes(b"pt")
            self.assertTrue(
                pc.resolve_preferred_checkpoint(
                    out_dir,
                    "nope",
                    include_slot_f1=False,
                    include_last=False,
                    require_exists=True,
                ).endswith("only.pt")
            )
            self.assertEqual(
                pc.resolve_preferred_checkpoint(out_dir, "m", model_path="explicit.pt"),
                "explicit.pt",
            )
            empty_dir = pathlib.Path(tmp) / "empty2"
            empty_dir.mkdir()
            self.assertTrue(
                pc.resolve_preferred_checkpoint(
                    empty_dir, "m", include_slot_f1=False, require_exists=False
                ).endswith("m.pt")
            )

        # load_train_val_splits empty errors and success path.
        ok_ds = types.SimpleNamespace(load_split_charts=lambda _cfg, sp: [sp])
        tr, va = pc.load_train_val_splits(ok_ds, object())
        self.assertEqual((tr, va), (["train"], ["val"]))
        empty_tr_ds = types.SimpleNamespace(
            load_split_charts=lambda _cfg, sp: [] if sp == "train" else ["v"]
        )
        with self.assertRaises(ValueError):
            pc.load_train_val_splits(empty_tr_ds, object())
        empty_va_ds = types.SimpleNamespace(
            load_split_charts=lambda _cfg, sp: ["t"] if sp == "train" else []
        )
        with self.assertRaises(ValueError):
            pc.load_train_val_splits(empty_va_ds, object())

        # build_adam_optimizer plain Adam branch.
        adam_opt = pc.build_adam_optimizer(
            _DummyWrappedModel().parameters(), lr=1e-3, weight_decay=0.0, fused=False
        )
        self.assertIsInstance(adam_opt, torch.optim.Adam)

        # eval and train parser help-text branches + apply_train_cli_overrides.
        eval_p1 = pc.build_base_eval_parser("d", split_help="sh", device_help="dh")
        eval_p2 = pc.build_base_eval_parser("d")
        self.assertEqual(eval_p1.parse_args(["--config", "c"]).split, "val")
        self.assertEqual(eval_p2.parse_args(["--config", "c"]).device, "auto")
        train_p1 = pc.build_base_train_parser(
            "d",
            precision_help="ph",
            device_help="dh",
            include_fresh=True,
            fresh_help="fh",
        )
        train_p2 = pc.build_base_train_parser("d", include_fresh=False)
        self.assertEqual(train_p2.parse_args(["--config", "c"]).precision, "fp32")
        parsed = train_p1.parse_args(
            [
                "--config",
                "c",
                "--steps_per_epoch",
                "5",
                "--model_output_dir",
                "new_out",
                "--fresh",
            ]
        )
        mut_cfg = types.SimpleNamespace(
            epoch=1, steps_per_epoch=2, model_output_dir="old", resume=True
        )
        pc.apply_train_cli_overrides(mut_cfg, parsed, apply_fresh=True)
        self.assertEqual(mut_cfg.epoch, 1)
        self.assertEqual(mut_cfg.steps_per_epoch, 5)
        self.assertEqual(mut_cfg.model_output_dir, "new_out")
        self.assertFalse(mut_cfg.resume)
        mut_cfg.resume = True
        pc.apply_train_cli_overrides(mut_cfg, parsed, apply_fresh=False)
        self.assertTrue(mut_cfg.resume)


if __name__ == "__main__":
    unittest.main()
