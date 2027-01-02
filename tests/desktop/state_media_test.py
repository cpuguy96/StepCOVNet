from __future__ import annotations

import pathlib
import tempfile
import unittest
import wave
from unittest import mock

from stepcovnet.desktop import state as desktop_state
from stepcovnet.desktop import state_media


def _write_wav(path: pathlib.Path) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00\x00\x00" * 1600)


class StateMediaHardeningTest(unittest.TestCase):
    def test_cover_cache_sanitizes_ext_heals_corrupt_files_and_handles_symlink_loops(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "song.wav"
            _write_wav(audio)
            reg = state_media.MediaRegistry(token="tok")

            # Traversal / unknown cover extensions fall back to .jpg under desktop_covers/.
            payload = b"\x89PNG\r\n\x1a\ncover-bytes"
            for bad_ext in ("/../escape.txt", ".png/../../pwn", ".svg", "   "):
                meta_bad = desktop_state.audio_metadata.AudioMetadata(
                    title="Track",
                    cover_art_bytes=payload,
                    cover_art_ext=bad_ext,
                )
                with mock.patch.object(
                    desktop_state.audio_metadata,
                    "read_audio_metadata",
                    return_value=meta_bad,
                    autospec=True,
                ):
                    info = state_media.inspect_track(
                        audio, media_registry=reg, cache_dir=tmp_p
                    )
                cover = reg.resolve(info["cover_media_id"])
                assert cover is not None
                self.assertEqual(cover.parent, (tmp_p / "desktop_covers").resolve())
                self.assertEqual(cover.suffix, ".jpg")
                self.assertEqual(cover.read_bytes(), payload)
                self.assertFalse((tmp_p / "escape.txt").exists())

            # Uppercase/dotless allowed extensions normalize cleanly and heal 0-byte cache.
            cover_dir = tmp_p / "desktop_covers"
            cached_jpg = next(cover_dir.glob("cover_*.jpg"))
            cached_jpg.write_bytes(b"")
            meta_upper = desktop_state.audio_metadata.AudioMetadata(
                title="Track",
                cover_art_bytes=payload,
                cover_art_ext="  JPG ",
            )
            with mock.patch.object(
                desktop_state.audio_metadata,
                "read_audio_metadata",
                return_value=meta_upper,
                autospec=True,
            ):
                state_media.inspect_track(audio, media_registry=reg, cache_dir=tmp_p)
            self.assertEqual(cached_jpg.read_bytes(), payload)

            # Planted symlink at cached cover path is atomically replaced without modifying target.
            outside = tmp_p / "outside_target.jpg"
            outside.write_bytes(b"A" * len(payload))
            cached_jpg.unlink()
            cached_jpg.symlink_to(outside)
            with mock.patch.object(
                desktop_state.audio_metadata,
                "read_audio_metadata",
                return_value=meta_upper,
                autospec=True,
            ):
                state_media.inspect_track(audio, media_registry=reg, cache_dir=tmp_p)
            self.assertFalse(cached_jpg.is_symlink())
            self.assertEqual(cached_jpg.read_bytes(), payload)
            self.assertEqual(outside.read_bytes(), b"A" * len(payload))

            # Atomic write cleans up its temp file when replacing a directory fails.
            cached_jpg.unlink()
            cached_jpg.mkdir()
            with (
                mock.patch.object(
                    desktop_state.audio_metadata,
                    "read_audio_metadata",
                    return_value=meta_upper,
                    autospec=True,
                ),
                self.assertRaises(OSError),
            ):
                state_media.inspect_track(audio, media_registry=reg, cache_dir=tmp_p)
            self.assertEqual(list(cover_dir.glob("*.tmp")), [])

            # Real symlink loops and directories fail cleanly instead of leaking RuntimeError.
            loop_dir = tmp_p / "loop_song"
            loop_dir.mkdir()
            loop_a = loop_dir / "loop_a.wav"
            loop_b = loop_dir / "loop_b.wav"
            loop_a.symlink_to(loop_b)
            loop_b.symlink_to(loop_a)
            with self.assertRaises(FileNotFoundError):
                reg.register(loop_a)
            with self.assertRaises(FileNotFoundError):
                reg.register(loop_dir)
            with self.assertRaises(FileNotFoundError):
                state_media.inspect_track(loop_a, media_registry=reg, cache_dir=tmp_p)
            with self.assertRaises(FileNotFoundError):
                state_media.inspect_track(loop_dir, media_registry=reg, cache_dir=tmp_p)

            loop_audio = loop_dir / "ok.wav"
            _write_wav(loop_audio)
            jk_a = loop_dir / "jacket_a.png"
            jk_b = loop_dir / "jacket_b.png"
            jk_a.symlink_to(jk_b)
            jk_b.symlink_to(jk_a)
            sm_media = state_media.require_sm_media()
            with mock.patch.object(
                sm_media,
                "discover_sibling_media",
                autospec=True,
                return_value=sm_media.SiblingMedia(jacket=jk_a),
            ):
                loop_info = state_media.inspect_track(
                    loop_audio, media_registry=reg, cache_dir=tmp_p
                )
            self.assertEqual(loop_info["cover_url"], "")

    def test_recent_charts_store_pop_and_clear_removes_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = state_media.RecentChartsStore(cache_dir=pathlib.Path(tmp))
            store.upsert({"id": "c1", "sm_path": "/tmp/c1.sm"})
            store.upsert({"id": "c2", "sm_path": "/tmp/c2.sm"})
            popped = store.pop("c1")
            self.assertIsNotNone(popped)
            self.assertEqual([item["id"] for item in store.list()], ["c2"])
            self.assertEqual(store.clear(), 1)
            self.assertEqual(store.list(), [])


if __name__ == "__main__":
    unittest.main()
