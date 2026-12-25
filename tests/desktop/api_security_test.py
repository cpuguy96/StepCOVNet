import http.client
import json
import pathlib
import tempfile
import unittest
import wave
from unittest import mock

from stepcovnet.desktop import api as desktop_api
from stepcovnet.desktop import state as desktop_state


def _write_wav(path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x01\x02" * 800)


def _request(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: dict | None = None,
) -> tuple[int, http.client.HTTPMessage, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    hdrs = dict(headers or {})
    raw_body: bytes | None = None
    if body is not None:
        raw_body = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
        hdrs["Content-Length"] = str(len(raw_body))
    try:
        conn.request(method, path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, resp.headers, resp.read()
    finally:
        conn.close()


class DesktopApiSecurityBoundaryTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.dist = self.root / "dist"
        self.dist.mkdir()
        (self.dist / "index.html").write_text(
            "<html><head></head><body>ok</body></html>", encoding="utf-8"
        )
        gen_stub = mock.Mock(
            spec=[
                "load_arrow_model_auto",
                "generate_output_data",
                "export_stepmania_song_folder",
            ]
        )
        pretrained_stub = mock.Mock(
            spec=["resolve_onset_model_path", "resolve_arrow_model_path"]
        )
        pretrained_stub.resolve_onset_model_path.return_value = "o.pt"
        pretrained_stub.resolve_arrow_model_path.return_value = "a.pt"
        bt_stub = mock.Mock(spec=["load_onset_model_auto"])
        bt_stub.load_onset_model_auto.return_value = "onset"
        self.state = desktop_state.DesktopState(
            app_root=self.root / "app",
            cache_dir=self.root / "cache",
            generator_mod=gen_stub,
            beat_tracking_mod=bt_stub,
            pretrained_mod=pretrained_stub,
        )
        self.server = desktop_api.DesktopApiServer(
            self.state, ui_dist_dir=self.dist
        ).start()
        self.port = self.server.port
        self.tok_hdr = {desktop_api.TOKEN_HEADER: self.server.token}

    def tearDown(self) -> None:
        self.server.stop()
        self._tmp.cleanup()

    def test_path_boundary_rejects_system_unc_and_null_byte_paths(self) -> None:
        song_dir = self.root / "MySong"
        song_dir.mkdir()
        sm_path = song_dir / "MySong.sm"
        sm_path.write_text("#TITLE:MySong;\n#OFFSET:0.0;\n", encoding="utf-8")
        self.state.record_chart(
            {
                "id": "sec1",
                "title": "MySong",
                "sm_path": str(sm_path),
                "song_dir": str(song_dir),
                "saved": True,
            }
        )

        # Sensitive OS paths, UNC shares, and null bytes are rejected with 400.
        blocked_requests = [
            ("/api/track/inspect", {"audio_path": "/etc/passwd"}),
            ("/api/track/inspect", {"audio_path": "//evil-host/share/song.wav"}),
            ("/api/track/inspect", {"audio_path": r"\\evil-host\share\song.wav"}),
            ("/api/track/inspect", {"audio_path": f"{self.root}/bad\x00.wav"}),
            ("/api/system/reveal", {"path": "/etc/passwd"}),
            ("/api/charts/sec1/polish", {"cover_image_path": "/etc/passwd"}),
            ("/api/charts/sec1/save", {"output_dir": "/etc/stepcovnet"}),
            ("/api/charts/sec1/export-zip", {"dest_path": "/etc/evil.zip"}),
            ("/api/models/import", {"folder_path": "/etc"}),
            ("/api/jobs", {"audio_path": "/etc/passwd", "output_dir": ""}),
            (
                "/api/jobs",
                {"audio_path": str(self.root / "a.wav"), "output_dir": "/etc/out"},
            ),
            ("/api/queue/add", {"paths": ["/etc/passwd"]}),
            ("/api/queue/start", {"output_dir": "/etc/out"}),
            ("/api/prefs", {"saved_output_dir": "/etc/out"}),
            (
                "/api/prefs",
                {"settings": {"onset_model_path": "/etc/evil.pt"}},
            ),
            (
                "/api/prefs",
                {"settings": {"preset": "../../etc/passwd"}},
            ),
            ("/api/models/download", {"preset": "/etc/passwd"}),
        ]
        for ep, payload in blocked_requests:
            st, _, _ = _request(
                self.port, "POST", ep, headers=self.tok_hdr, body=payload
            )
            self.assertEqual(st, 400, msg=f"{ep} {payload!r}")

        # Symlink inside an allowed root pointing outside allowed roots is rejected.
        escape_link = self.root / "escape.wav"
        escape_link.symlink_to("/etc/passwd")
        st_esc, _, _ = _request(
            self.port,
            "POST",
            "/api/track/inspect",
            headers=self.tok_hdr,
            body={"audio_path": str(escape_link)},
        )
        self.assertEqual(st_esc, 400)

        # Relative path traversal resolving outside allowed roots is rejected.
        st_rel, _, _ = _request(
            self.port,
            "POST",
            "/api/track/inspect",
            headers=self.tok_hdr,
            body={"audio_path": "../../../../../../../etc/passwd"},
        )
        self.assertEqual(st_rel, 400)

        # Own-home shorthand (~ and ~/...) expands safely; ~otheruser is never expanded.
        with mock.patch.object(
            desktop_api, "reveal_in_file_manager", return_value=True, autospec=True
        ):
            st_tilde, _, _ = _request(
                self.port,
                "POST",
                "/api/system/reveal",
                headers=self.tok_hdr,
                body={"path": "~"},
            )
            self.assertEqual(st_tilde, 200)
            st_tilde_sub, _, _ = _request(
                self.port,
                "POST",
                "/api/system/reveal",
                headers=self.tok_hdr,
                body={"path": "~/stepcovnet_nonexistent_test_sub"},
            )
            self.assertEqual(st_tilde_sub, 200)
        st_tilde_esc, _, _ = _request(
            self.port,
            "POST",
            "/api/system/reveal",
            headers=self.tok_hdr,
            body={"path": "~/../../../../../../../etc/passwd"},
        )
        self.assertEqual(st_tilde_esc, 400)
        st_other_user, _, _ = _request(
            self.port,
            "POST",
            "/api/track/inspect",
            headers=self.tok_hdr,
            body={"audio_path": "~root/secret.wav"},
        )
        self.assertEqual(st_other_user, 404)

    def test_valid_local_root_exact_match_prefs_cover_and_platform_roots(self) -> None:
        song_dir = self.root / "ValidSong"
        song_dir.mkdir()
        sm_path = song_dir / "ValidSong.sm"
        sm_path.write_text("#TITLE:ValidSong;\n#OFFSET:0.0;\n", encoding="utf-8")
        cover_path = self.root / "art.png"
        cover_path.write_bytes(b"\x89PNG\r\n\x1a\n")
        model_path = self.root / "custom.pt"
        model_path.write_bytes(b"pt")
        audio_path = self.root / "track.wav"
        _write_wav(audio_path)

        self.state.record_chart(
            {
                "id": "sec2",
                "title": "ValidSong",
                "sm_path": str(sm_path),
                "song_dir": str(song_dir),
                "saved": True,
            }
        )

        # Valid local prefs paths (saved_output_dir + model paths) succeed.
        st_prefs, _, raw_prefs = _request(
            self.port,
            "POST",
            "/api/prefs",
            headers=self.tok_hdr,
            body={
                "remember_output_folder": True,
                "saved_output_dir": str(self.state.app_root),
                "settings": {
                    "onset_model_path": str(model_path),
                    "arrow_model_path": str(model_path),
                },
            },
        )
        self.assertEqual(st_prefs, 200)
        self.assertEqual(
            json.loads(raw_prefs)["saved_output_dir"],
            str(self.state.app_root.resolve()),
        )

        # Valid cover image inside allowed root succeeds on polish.
        st_pol, _, _ = _request(
            self.port,
            "POST",
            "/api/charts/sec2/polish",
            headers=self.tok_hdr,
            body={"cover_image_path": str(cover_path)},
        )
        self.assertEqual(st_pol, 200)

        # Exact match on an allowed root (state.app_root) + duplicate-root dedup + cross-root symlink.
        self.state.app_root.mkdir(parents=True, exist_ok=True)
        self.state.cache_dir.mkdir(parents=True, exist_ok=True)
        cross_root_link = self.state.app_root / "to_cache_root"
        cross_root_link.symlink_to(self.state.cache_dir)
        with (
            mock.patch.object(
                desktop_api.tempfile,
                "gettempdir",
                return_value=str(self.state.app_root),
                autospec=True,
            ),
            mock.patch.object(
                desktop_api, "reveal_in_file_manager", return_value=True, autospec=True
            ),
        ):
            st_rev, _, raw_rev = _request(
                self.port,
                "POST",
                "/api/system/reveal",
                headers=self.tok_hdr,
                body={"path": str(self.state.app_root)},
            )
            self.assertEqual(st_rev, 200)
            self.assertTrue(json.loads(raw_rev)["ok"])

            st_cross, _, raw_cross = _request(
                self.port,
                "POST",
                "/api/system/reveal",
                headers=self.tok_hdr,
                body={"path": str(cross_root_link)},
            )
            self.assertEqual(st_cross, 200)
            self.assertTrue(json.loads(raw_cross)["ok"])

        # Blank audio_path on /api/jobs hits JobManager validation (400).
        st_blank_job, _, _ = _request(
            self.port,
            "POST",
            "/api/jobs",
            headers=self.tok_hdr,
            body={"audio_path": "", "output_dir": ""},
        )
        self.assertEqual(st_blank_job, 400)

        # Queue start with no output_dir and no settings dict still validates cleanly.
        st_q_empty, _, _ = _request(
            self.port,
            "POST",
            "/api/queue/start",
            headers=self.tok_hdr,
            body={},
        )
        self.assertEqual(st_q_empty, 400)

        # Queue add with blank entry skipped and no output_dir.
        st_q_add, _, _ = _request(
            self.port,
            "POST",
            "/api/queue/add",
            headers=self.tok_hdr,
            body={"paths": ["", str(audio_path)]},
        )
        self.assertEqual(st_q_add, 200)

        # Platform-specific allowed-root branches (darwin and win32) work cleanly.
        with (
            mock.patch.object(desktop_api.sys, "platform", "darwin"),
            mock.patch.object(
                desktop_api, "reveal_in_file_manager", return_value=True, autospec=True
            ),
        ):
            st_mac, _, _ = _request(
                self.port,
                "POST",
                "/api/system/reveal",
                headers=self.tok_hdr,
                body={"path": str(audio_path)},
            )
            self.assertEqual(st_mac, 200)

        with (
            mock.patch.object(desktop_api.sys, "platform", "win32"),
            mock.patch.object(
                pathlib.Path,
                "is_dir",
                side_effect=lambda self: str(self) == "C:\\",
                autospec=True,
            ),
            mock.patch.object(
                desktop_api, "reveal_in_file_manager", return_value=True, autospec=True
            ),
        ):
            st_win, _, _ = _request(
                self.port,
                "POST",
                "/api/system/reveal",
                headers=self.tok_hdr,
                body={"path": str(audio_path)},
            )
            self.assertEqual(st_win, 200)

        # Dialog endpoints allowlist kind, title, and save_zip filename.
        with (
            mock.patch.object(
                desktop_api.desktop_dialogs,
                "pick_file",
                return_value="",
                autospec=True,
            ) as m_pf,
            mock.patch.object(
                desktop_api.desktop_dialogs,
                "pick_folder",
                return_value="",
                autospec=True,
            ) as m_pd,
            mock.patch.object(
                desktop_api.desktop_dialogs,
                "save_zip",
                return_value="",
                autospec=True,
            ) as m_sz,
        ):
            _request(
                self.port,
                "POST",
                "/api/dialogs/pick-file",
                headers=self.tok_hdr,
                body={"kind": "--evil", "title": "$(whoami)"},
            )
            m_pf.assert_called_once_with("audio", title=None)
            _request(
                self.port,
                "POST",
                "/api/dialogs/pick-folder",
                headers=self.tok_hdr,
                body={"title": "$(whoami)"},
            )
            m_pd.assert_called_once_with(title="Select Output Folder")
            _request(
                self.port,
                "POST",
                "/api/dialogs/save-zip",
                headers=self.tok_hdr,
                body={"default_name": "--evil.zip"},
            )
            m_sz.assert_called_once_with(default_name="chart.zip")


if __name__ == "__main__":
    unittest.main()
