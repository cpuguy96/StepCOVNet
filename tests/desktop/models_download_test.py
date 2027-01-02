from __future__ import annotations

import hashlib
import json
import os
import pathlib
import tempfile
import threading
import unittest
from unittest import mock

from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import models as desktop_models
from tests.desktop import _models_test_helpers as _h


class ModelsDownloadManagerTest(unittest.TestCase):
    def test_download_manager_default_and_mirror_and_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            mgr = desktop_models.ModelDownloadManager(app_root=root)
            self.assertIsNone(mgr.subscribe("unknown"))
            self.assertIsNone(mgr.get("unknown"))

            with (
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "resolve_weights_base_url",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.pretrained,
                    "resolve_onset_model_path",
                    return_value="/tmp/o.pt",
                    autospec=True,
                ) as m_o,
                mock.patch.object(
                    desktop_models.pretrained,
                    "resolve_arrow_model_path",
                    return_value="/tmp/a.pt",
                    autospec=True,
                ) as m_a,
            ):
                finished_before_done: list[bool] = []
                finish_count = [0]

                def _on_fin() -> None:
                    finish_count[0] += 1

                snap = mgr.start("default", on_finish=_on_fin)
                q = mgr.subscribe(snap["download_id"])
                assert q is not None
                events = []
                while True:
                    item = q.get(timeout=5.0)
                    if item is None:
                        break
                    if item["status"] == "done":
                        finished_before_done.append(finish_count[0] == 1)
                    events.append(item)
                mgr.unsubscribe(snap["download_id"], q)
                self.assertEqual(events[-1]["status"], "done")
                self.assertEqual(finished_before_done, [True])
                self.assertEqual(finish_count[0], 1)
                m_o.assert_called_once_with(None)
                m_a.assert_called_once_with(None)

            def _fake_ensure(
                _preset: str,
                *,
                app_root: pathlib.Path,
                base_url: str | None = None,
                progress_cb: object = None,
            ) -> list[pathlib.Path]:
                assert callable(progress_cb)
                progress_cb("models/s1.pt", 50, 100)
                return [app_root / "models/s1.pt"]

            with (
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "resolve_weights_base_url",
                    return_value="https://mirror.example",
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "ensure_preset_weights",
                    side_effect=_fake_ensure,
                    autospec=True,
                ),
            ):
                snap2 = mgr.start("fast")
                q2 = mgr.subscribe(snap2["download_id"])
                assert q2 is not None
                ev2 = []
                while True:
                    item = q2.get(timeout=5.0)
                    if item is None:
                        break
                    ev2.append(item)
                self.assertEqual(ev2[-1]["status"], "done")
                snap2_done = mgr.get(snap2["download_id"])
                assert snap2_done is not None
                self.assertEqual(snap2_done["status"], "done")

            with (
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "resolve_weights_base_url",
                    return_value=None,
                    autospec=True,
                ),
            ):
                snap_custom = mgr.start("custom")
                q_custom = mgr.subscribe(snap_custom["download_id"])
                assert q_custom is not None
                ev_custom = []
                while True:
                    item = q_custom.get(timeout=5.0)
                    if item is None:
                        break
                    ev_custom.append(item)
                self.assertEqual(ev_custom[-1]["status"], "error")
                self.assertIn("Custom", ev_custom[-1]["error"])

                snap_nomirror = mgr.start("fast")
                q_nm = mgr.subscribe(snap_nomirror["download_id"])
                assert q_nm is not None
                ev_nm = []
                while True:
                    item = q_nm.get(timeout=5.0)
                    if item is None:
                        break
                    ev_nm.append(item)
                self.assertEqual(ev_nm[-1]["status"], "error")
                self.assertIn("mirror", ev_nm[-1]["error"].lower())

            with (
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "resolve_weights_base_url",
                    side_effect=RuntimeError("boom"),
                    autospec=True,
                ),
            ):
                snap3 = mgr.start("champion")
                q3 = mgr.subscribe(snap3["download_id"])
                assert q3 is not None
                ev3 = []
                while True:
                    item = q3.get(timeout=5.0)
                    if item is None:
                        break
                    ev3.append(item)
                self.assertEqual(ev3[-1]["status"], "error")
                self.assertIn("boom", ev3[-1]["error"])

    def test_download_manager_live_subscribe_unsubscribe_and_completed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            mgr = desktop_models.ModelDownloadManager(app_root=root)
            started = threading.Event()
            release = threading.Event()

            def _gated_ensure(
                _preset: str,
                *,
                app_root: pathlib.Path,
                base_url: str | None = None,
                progress_cb: object = None,
            ) -> list[pathlib.Path]:
                started.set()
                release.wait(timeout=5.0)
                assert callable(progress_cb)
                progress_cb("models/s1.pt", -10, 100)
                progress_cb("models/s1.pt", 25, 100)
                progress_cb("models/s1.pt", 50, None)
                return [app_root / "models/s1.pt"]

            with (
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "resolve_weights_base_url",
                    return_value="https://mirror.example",
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "ensure_preset_weights",
                    side_effect=_gated_ensure,
                    autospec=True,
                ),
            ):
                snap = mgr.start("fast")
                dl_id = snap["download_id"]
                self.assertTrue(started.wait(timeout=5.0))
                q_keep = mgr.subscribe(dl_id)
                q_drop = mgr.subscribe(dl_id)
                assert q_keep is not None and q_drop is not None
                mgr.unsubscribe(dl_id, q_drop)
                release.set()

                events: list[dict[str, object]] = []
                while True:
                    item = q_keep.get(timeout=5.0)
                    if item is None:
                        break
                    events.append(item)

            self.assertTrue(any(e["current_file"] == "models/s1.pt" for e in events))
            self.assertTrue(
                all(
                    isinstance(e["progress"], (int, float)) and e["progress"] >= 0.0
                    for e in events
                )
            )
            self.assertEqual(events[-1]["status"], "done")
            drop_ev = q_drop.get(timeout=1.0)
            assert drop_ev is not None
            self.assertEqual(drop_ev["status"], "running")
            self.assertTrue(q_drop.empty())

            q_after = mgr.subscribe(dl_id)
            assert q_after is not None
            after_ev = q_after.get(timeout=1.0)
            assert after_ev is not None
            self.assertEqual(after_ev["status"], "done")
            self.assertIsNone(q_after.get(timeout=1.0))

    def test_preset_mirror_downloadable_requires_sha256_on_https_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "app"
            pdir = root / "app" / "configs" / "generation"
            pdir.mkdir(parents=True)
            (pdir / "fast.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "fast",
                        "version": "v1",
                        "description": "Unhashed test preset",
                        "stage1": {
                            "models": [{"path": "models/release/s1.pt", "weight": 1.0}]
                        },
                        "stage2": {
                            "models": [{"path": "models/release/s2.pt", "weight": 1.0}]
                        },
                    }
                ),
                encoding="utf-8",
            )
            env = {
                desktop_models.presets.APP_ROOT_ENV_VAR: str(root),
                desktop_models.presets.PRESETS_ENV_VAR: str(pdir),
                "STEPCOVNET_WEIGHTS_BASE_URL": "https://mirror.example/weights",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                self.assertFalse(
                    desktop_models.preset_mirror_downloadable(
                        "fast",
                        mirror_url="https://mirror.example/weights",
                        app_root=root,
                    )
                )
                with mock.patch.object(
                    desktop_models.desktop_launch,
                    "collect_preset_download_items",
                    return_value=[],
                    autospec=True,
                ):
                    self.assertFalse(
                        desktop_models.preset_mirror_downloadable(
                            "fast",
                            mirror_url="https://mirror.example/weights",
                            app_root=root,
                        )
                    )
                overview = desktop_models.get_models_overview(
                    desktop_models.ModelSessionCache(), app_root=root
                )
            fast_entry = next(p for p in overview["presets"] if p["key"] == "fast")
            self.assertFalse(fast_entry["mirror_available"])
            self.assertFalse(fast_entry["update_requires_app_upgrade"])

            # Cached incompatible_presets from remote sync surfaces app-upgrade hint.
            ov_dir = root / "presets"
            ov_dir.mkdir(parents=True, exist_ok=True)
            (ov_dir / ".preset_sync_state.json").write_text(
                json.dumps({"checked_at": 1.0, "incompatible_presets": ["fast"]}),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, env, clear=False):
                overview_incompat = desktop_models.get_models_overview(
                    desktop_models.ModelSessionCache(), app_root=root
                )
            fast_incompat = next(
                p for p in overview_incompat["presets"] if p["key"] == "fast"
            )
            self.assertTrue(fast_incompat["update_requires_app_upgrade"])

            # Malformed non-list incompatible_presets in sync state fails safe.
            (ov_dir / ".preset_sync_state.json").write_text(
                json.dumps({"checked_at": 1.0, "incompatible_presets": 123}),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, env, clear=False):
                overview_bad_state = desktop_models.get_models_overview(
                    desktop_models.ModelSessionCache(), app_root=root
                )
            fast_bad_state = next(
                p for p in overview_bad_state["presets"] if p["key"] == "fast"
            )
            self.assertFalse(fast_bad_state["update_requires_app_upgrade"])

            # Overlay-only checkpoint path is counted in disk footprint and import.
            ov_s1_bytes = b"overlay-s1-ckpt-payload"
            ov_s2_bytes = b"overlay-s2-ckpt-payload"
            ov_s1_rel = "models/custom_overlay/ov_s1.pt"
            ov_s2_rel = "models/custom_overlay/ov_s2.pt"
            _h._write_preset(
                ov_dir,
                "fast",
                ov_s1_rel,
                hashlib.sha256(ov_s1_bytes).hexdigest(),
                ov_s2_rel,
                hashlib.sha256(ov_s2_bytes).hexdigest(),
            )
            # Bump overlay version so it shadows bundled fast.json.
            ov_json = json.loads((ov_dir / "fast.json").read_text(encoding="utf-8"))
            ov_json["version"] = "2026.12.29-overlay-test"
            (ov_dir / "fast.json").write_text(json.dumps(ov_json), encoding="utf-8")

            incoming_ov = pathlib.Path(tmp) / "incoming_overlay"
            incoming_ov.mkdir()
            (incoming_ov / "renamed_s1.pt").write_bytes(ov_s1_bytes)
            (incoming_ov / "renamed_s2.pt").write_bytes(ov_s2_bytes)
            with mock.patch.dict(os.environ, env, clear=False):
                imported_ov = desktop_models.import_local_models_folder(
                    incoming_ov, app_root=root
                )
                overview_ov = desktop_models.get_models_overview(
                    desktop_models.ModelSessionCache(), app_root=root
                )
            self.assertIn(ov_s1_rel, imported_ov)
            self.assertIn(ov_s2_rel, imported_ov)
            self.assertGreaterEqual(
                overview_ov["disk"]["models_bytes"],
                len(ov_s1_bytes) + len(ov_s2_bytes),
            )

            # ModelDownloadManager falls back to seen_order when manifest lookup fails.
            mgr_fb = desktop_models.ModelDownloadManager(app_root=root)

            def _ensure_two_calls(
                _preset: str,
                *,
                app_root: pathlib.Path,
                base_url: str | None = None,
                progress_cb: object = None,
            ) -> list[pathlib.Path]:
                assert callable(progress_cb)
                progress_cb("models/a.pt", 10, 100)
                progress_cb("models/a.pt", 100, 100)
                return [app_root / "models/a.pt"]

            with (
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "resolve_weights_base_url",
                    return_value="https://mirror.example/weights",
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "collect_preset_download_items",
                    side_effect=FileNotFoundError("no manifest"),
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "ensure_preset_weights",
                    side_effect=_ensure_two_calls,
                    autospec=True,
                ),
            ):
                snap_fb = mgr_fb.start("fast")
                q_fb = mgr_fb.subscribe(snap_fb["download_id"])
                assert q_fb is not None
                evs_fb = []
                while True:
                    it = q_fb.get(timeout=5.0)
                    if it is None:
                        break
                    evs_fb.append(it)
            self.assertEqual(evs_fb[-1]["status"], "done")

    def test_download_manager_raising_on_finish_still_emits_terminal_events(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            logs = desktop_logs.DesktopLogBuffer()
            mgr = desktop_models.ModelDownloadManager(app_root=root, logs=logs)

            # Error path: a failing on_finish callback must not hang SSE or leave is_running True.
            err_calls = [0]

            def _bad_finish_err() -> None:
                err_calls[0] += 1
                raise RuntimeError("cleanup crash")

            with mock.patch.object(
                desktop_models.desktop_launch,
                "resolve_weights_base_url",
                side_effect=RuntimeError("mirror unreachable"),
                autospec=True,
            ):
                snap_err = mgr.start("champion", on_finish=_bad_finish_err)
                q_err = mgr.subscribe(snap_err["download_id"])
                assert q_err is not None
                evs_err = []
                while True:
                    item = q_err.get(timeout=5.0)
                    if item is None:
                        break
                    evs_err.append(item)
            self.assertEqual(err_calls[0], 1)
            self.assertEqual(evs_err[-1]["status"], "error")
            self.assertIn("mirror unreachable", evs_err[-1]["error"])
            self.assertFalse(mgr.is_running())

            # Success path: a failing on_finish callback still emits done and cleans up.
            ok_calls = [0]

            def _bad_finish_ok() -> None:
                ok_calls[0] += 1
                raise RuntimeError("post-hook crash")

            with (
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "resolve_weights_base_url",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.pretrained,
                    "resolve_onset_model_path",
                    return_value="/tmp/o.pt",
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.pretrained,
                    "resolve_arrow_model_path",
                    return_value="/tmp/a.pt",
                    autospec=True,
                ),
            ):
                snap_ok = mgr.start("default", on_finish=_bad_finish_ok)
                q_ok = mgr.subscribe(snap_ok["download_id"])
                assert q_ok is not None
                evs_ok = []
                while True:
                    item = q_ok.get(timeout=5.0)
                    if item is None:
                        break
                    evs_ok.append(item)
            self.assertEqual(ok_calls[0], 1)
            self.assertEqual(evs_ok[-1]["status"], "done")
            self.assertFalse(mgr.is_running())
            entries = logs.snapshot()["entries"]
            joined_logs = "\n".join(str(e["text"]) for e in entries)
            self.assertIn("finish callback failed", joined_logs)
            self.assertIn("mirror unreachable", joined_logs)


if __name__ == "__main__":
    unittest.main()
