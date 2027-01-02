import os
import pathlib
import tempfile
import unittest
import wave
from unittest import mock

from stepcovnet.desktop import state as desktop_state
from stepcovnet.desktop import state_media, state_prefs


def _write_wav(path: pathlib.Path) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00\x00\x00" * 1600)


class DesktopPrefsAndSettingsTest(unittest.TestCase):
    def test_defaults_never_guess_output_folder_and_walkthrough_false(self) -> None:
        prefs = desktop_state.DesktopPrefs()
        self.assertFalse(prefs.remember_output_folder)
        self.assertEqual(prefs.saved_output_dir, "")
        self.assertFalse(prefs.walkthrough_completed)

        # Even if saved_output_dir is supplied while remember_output_folder is False,
        # it is cleared on serialize & load.
        parsed = desktop_state.DesktopPrefs.from_dict(
            {
                "remember_output_folder": False,
                "saved_output_dir": "/should/not/persist",
                "window_width": 500,
                "window_height": 200,
                "window_x": 12,
                "window_y": True,
                "settings": {
                    "difficulties": ["challenge", "hard", "hard", "unknown"],
                    "export_song_folder": False,
                    "bpm": "140",
                    "output_format": "txt",
                    "threshold": "0.45",
                    "use_post_processing": True,
                },
            }
        )
        self.assertEqual(parsed.saved_output_dir, "")
        self.assertEqual(parsed.window_width, 940)
        self.assertEqual(parsed.window_height, 640)
        self.assertEqual(parsed.window_x, 12)
        self.assertIsNone(parsed.window_y)
        self.assertEqual(parsed.settings.difficulties, ["Hard", "Challenge"])
        self.assertFalse(parsed.settings.export_song_folder)
        self.assertEqual(parsed.settings.bpm, 140)
        self.assertEqual(
            desktop_state.DesktopSettings.from_dict({"difficulties": []}).difficulties,
            list(desktop_state.ALL_DIFFICULTIES),
        )
        self.assertEqual(
            desktop_state.normalize_difficulties("Hard"),
            list(desktop_state.ALL_DIFFICULTIES),
        )
        self.assertIsNone(desktop_state.DesktopSettings.from_dict({"bpm": "bad"}).bpm)
        bad_dims = desktop_state.DesktopPrefs.from_dict(
            {"window_width": "bad", "window_height": None}
        )
        self.assertEqual(bad_dims.window_width, 1240)
        self.assertEqual(bad_dims.window_height, 800)

    def test_select_default_preset_resolution_order(self) -> None:
        with (
            mock.patch.object(
                desktop_state.presets,
                "list_presets",
                return_value=("fast", "champion"),
                autospec=True,
            ),
            mock.patch.object(
                desktop_state.preset_loading,
                "preset_checkpoints_available",
                side_effect=lambda name: name == "fast",
                autospec=True,
            ),
        ):
            self.assertEqual(desktop_state.select_default_preset(), "fast")

        with (
            mock.patch.object(
                desktop_state.presets,
                "list_presets",
                return_value=("fast", "champion"),
                autospec=True,
            ),
            mock.patch.object(
                desktop_state.preset_loading,
                "preset_checkpoints_available",
                side_effect=lambda name: name == "champion",
                autospec=True,
            ),
        ):
            self.assertEqual(desktop_state.select_default_preset(), "champion")

        with (
            mock.patch.object(
                desktop_state.presets,
                "list_presets",
                return_value=("fast", "champion"),
                autospec=True,
            ),
            mock.patch.object(
                desktop_state.preset_loading,
                "preset_checkpoints_available",
                return_value=False,
                autospec=True,
            ),
        ):
            self.assertEqual(desktop_state.select_default_preset(), "fast")

        with (
            mock.patch.object(
                desktop_state.presets,
                "list_presets",
                return_value=("custom_only",),
                autospec=True,
            ),
            mock.patch.object(
                desktop_state.preset_loading,
                "preset_checkpoints_available",
                return_value=False,
                autospec=True,
            ),
        ):
            self.assertEqual(desktop_state.select_default_preset(), "default")

    def test_save_and_load_prefs_roundtrip_and_corrupt_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = pathlib.Path(tmp)
            self.assertFalse(desktop_state.load_prefs(cache_dir).walkthrough_completed)
            prefs = desktop_state.DesktopPrefs(
                remember_output_folder=True,
                saved_output_dir="/chosen/out",
                walkthrough_completed=True,
                settings=desktop_state.DesktopSettings(bpm=140),
            )
            path = desktop_state.save_prefs(prefs, cache_dir)
            self.assertTrue(path.is_file())
            reloaded = desktop_state.load_prefs(cache_dir)
            self.assertTrue(reloaded.remember_output_folder)
            self.assertEqual(reloaded.saved_output_dir, "/chosen/out")
            self.assertTrue(reloaded.walkthrough_completed)
            self.assertIsNone(reloaded.settings.bpm)

            path.write_text("{broken", encoding="utf-8")
            self.assertFalse(desktop_state.load_prefs(cache_dir).remember_output_folder)


class MediaInspectAndRecentChartsTest(unittest.TestCase):
    def test_media_registry_and_inspect_track_with_cover(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "song.wav"
            _write_wav(audio)
            reg = desktop_state.MediaRegistry(token="tok123")
            with self.assertRaises(FileNotFoundError):
                reg.register(tmp_p / "missing.wav")
            self.assertIsNone(reg.resolve("nonexistent"))

            fake_meta = desktop_state.audio_metadata.AudioMetadata(
                title="Tagged Title",
                subtitle="Mix",
                artist="Tagged Artist",
                genre="Dance",
                cover_art_bytes=b"\x89PNG\r\n\x1a\ncover",
                cover_art_ext=".png",
            )
            with mock.patch.object(
                desktop_state.audio_metadata,
                "read_audio_metadata",
                return_value=fake_meta,
                autospec=True,
            ):
                info = desktop_state.inspect_track(
                    audio, media_registry=reg, cache_dir=tmp_p
                )
            self.assertEqual(info["title"], "Tagged Title")
            self.assertEqual(info["artist"], "Tagged Artist")
            self.assertEqual(info["channels"], 2)
            self.assertEqual(info["sample_rate"], 16000)
            self.assertIn("?token=tok123", info["audio_url"])
            self.assertIn("?token=tok123", info["cover_url"])
            resolved_cover = reg.resolve(info["cover_media_id"])
            self.assertIsNotNone(resolved_cover)
            self.assertEqual(reg.guess_mime_type(resolved_cover), "image/png")
            self.assertEqual(
                reg.guess_mime_type(pathlib.Path("notes.txt")), "text/plain"
            )
            self.assertEqual(
                reg.guess_mime_type(pathlib.Path("blob.unknownext999")),
                "application/octet-stream",
            )

            reg.set_token("tok456")
            self.assertIn("?token=tok456", reg.media_url(audio))
            reg_no_tok = desktop_state.MediaRegistry(token="")
            self.assertIn("?v=", reg_no_tok.media_url(audio))

            # Second inspect with identical cover bytes reuses cached cover file and
            # supports media_registry=None.
            with mock.patch.object(
                desktop_state.audio_metadata,
                "read_audio_metadata",
                return_value=fake_meta,
                autospec=True,
            ):
                no_reg = desktop_state.inspect_track(
                    audio, media_registry=None, cache_dir=tmp_p
                )
            self.assertEqual(no_reg["audio_url"], "")
            self.assertEqual(no_reg["cover_url"], "")

            # Real plain WAV without embedded cover art skips cover extraction.
            plain_info = desktop_state.inspect_track(
                audio, media_registry=reg, cache_dir=tmp_p
            )
            self.assertEqual(plain_info["cover_url"], "")

            # Sibling StepMania jacket art is discovered when audio has no embedded cover.
            sm_folder = tmp_p / "SANA MOLLETE NE ENTE"
            sm_folder.mkdir()
            sm_audio = sm_folder / "SANA MOLLETE NE ENTE.wav"
            _write_wav(sm_audio)
            sibling_jacket = sm_folder / "SANA MOLLETE NE ENTE-jacket.png"
            sibling_jacket.write_bytes(b"\x89PNG\r\n\x1a\njacket")
            (sm_folder / "SANA MOLLETE NE ENTE.sm").write_text(
                "#TITLE:SANA MOLLETE NE ENTE;\n"
                "#JACKET:SANA MOLLETE NE ENTE-jacket.png;\n"
                "#MUSIC:SANA MOLLETE NE ENTE.wav;\n",
                encoding="utf-8",
            )
            sib_info = desktop_state.inspect_track(
                sm_audio, media_registry=reg, cache_dir=tmp_p
            )
            self.assertEqual(sib_info["title"], "SANA MOLLETE NE ENTE")
            self.assertIn("?token=tok456", sib_info["cover_url"])
            self.assertEqual(
                reg.resolve(sib_info["cover_media_id"]), sibling_jacket.resolve()
            )

            # Embedded audio cover takes precedence over sibling jacket and skips
            # Pass 3 dimension probing.
            with (
                mock.patch.object(
                    desktop_state.audio_metadata,
                    "read_audio_metadata",
                    return_value=fake_meta,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_state.sm_media,
                    "discover_sibling_media",
                    autospec=True,
                    side_effect=desktop_state.sm_media.discover_sibling_media,
                ) as spy_sib,
            ):
                emb_info = desktop_state.inspect_track(
                    sm_audio, media_registry=reg, cache_dir=tmp_p
                )
            self.assertTrue(emb_info["cover_url"])
            self.assertNotEqual(
                reg.resolve(emb_info["cover_media_id"]), sibling_jacket.resolve()
            )
            self.assertFalse(spy_sib.call_args.kwargs["probe_image_dimensions"])

            # Non-image #JACKET, escaping symlinks, and in-dir symlink-to-non-image
            # are never registered by inspect_track.
            outside_art = tmp_p / "outside_secret.png"
            outside_art.write_bytes(b"\x89PNGout")
            sec_dir = tmp_p / "sec_song"
            sec_dir.mkdir()
            sec_audio = sec_dir / "sec.wav"
            _write_wav(sec_audio)
            (sec_dir / "sec.txt").write_text("not image", encoding="utf-8")
            (sec_dir / "sec-jacket.png").symlink_to(outside_art)
            (sec_dir / "fake_jacket.png").symlink_to(sec_dir / "sec.txt")
            (sec_dir / "sec.sm").write_text(
                "#MUSIC:sec.wav;\n#JACKET:fake_jacket.png;\n", encoding="utf-8"
            )
            sec_info = desktop_state.inspect_track(
                sec_audio, media_registry=reg, cache_dir=tmp_p
            )
            self.assertEqual(sec_info["cover_url"], "")

            # Defense-in-depth in inspect_track also rejects bad jacket paths (both
            # escaping, in-dir non-image symlink, and OSError on resolve).
            for bad_jacket in (outside_art, sec_dir / "fake_jacket.png"):
                with mock.patch.object(
                    desktop_state.sm_media,
                    "discover_sibling_media",
                    autospec=True,
                    return_value=desktop_state.sm_media.SiblingMedia(jacket=bad_jacket),
                ):
                    dod_info = desktop_state.inspect_track(
                        sec_audio, media_registry=reg, cache_dir=tmp_p
                    )
                self.assertEqual(dod_info["cover_url"], "")

            real_resolve = pathlib.Path.resolve

            def _fail_fake_jacket(
                self_p: pathlib.Path, strict: bool = False
            ) -> pathlib.Path:
                if self_p.name == "fake_jacket.png":
                    raise OSError("loop")
                return real_resolve(self_p, strict=strict)

            with (
                mock.patch.object(
                    desktop_state.sm_media,
                    "discover_sibling_media",
                    autospec=True,
                    return_value=desktop_state.sm_media.SiblingMedia(
                        jacket=sec_dir / "fake_jacket.png"
                    ),
                ),
                mock.patch.object(
                    pathlib.Path,
                    "resolve",
                    autospec=True,
                    side_effect=_fail_fake_jacket,
                ),
            ):
                oserr_info = desktop_state.inspect_track(
                    sec_audio, media_registry=reg, cache_dir=tmp_p
                )
            self.assertEqual(oserr_info["cover_url"], "")

            with self.assertRaises(FileNotFoundError):
                desktop_state.inspect_track(tmp_p / "missing.wav")
            unsupported = tmp_p / "notes.txt"
            unsupported.write_text("not audio", encoding="utf-8")
            with self.assertRaises(ValueError):
                desktop_state.inspect_track(unsupported)

    def test_recent_charts_bounded_to_12(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = desktop_state.RecentChartsStore(cache_dir=pathlib.Path(tmp))
            for idx in range(15):
                store.upsert(
                    {
                        "id": f"c{idx}",
                        "sm_path": f"/charts/{idx}.sm",
                        "sm_text": "drop me",
                    }
                )
            items = store.list()
            self.assertEqual(len(items), desktop_state.MAX_RECENT_CHARTS)
            self.assertEqual(items[0]["id"], "c14")
            self.assertIsNotNone(store.get("c14"))
            self.assertIsNone(store.get("c0"))

            reloaded = desktop_state.RecentChartsStore(cache_dir=pathlib.Path(tmp))
            self.assertEqual(len(reloaded.list()), 12)
            self.assertNotIn("sm_text", reloaded.list()[0])

            recent_file = pathlib.Path(tmp) / desktop_state.RECENT_FILENAME
            recent_file.write_text("{corrupt", encoding="utf-8")
            self.assertEqual(
                desktop_state.RecentChartsStore(cache_dir=pathlib.Path(tmp)).list(), []
            )
            recent_file.write_text('{"not": "a list"}', encoding="utf-8")
            self.assertEqual(
                desktop_state.RecentChartsStore(cache_dir=pathlib.Path(tmp)).list(), []
            )

    def test_desktop_state_bootstrap_and_hydrate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            song_dir = tmp_p / "song"
            song_dir.mkdir()
            audio = song_dir / "track.wav"
            _write_wav(audio)
            jacket = song_dir / "jacket.png"
            jacket.write_bytes(b"\x89PNG\r\n\x1a\n")
            sm_path = song_dir / "track.sm"
            sm_path.write_text("#TITLE:Hydrated;\n#BPMS:0=120;\n", encoding="utf-8")

            state = desktop_state.DesktopState(
                app_root=tmp_p, cache_dir=tmp_p / "cache", token="abc"
            )
            state.update_prefs(
                {"walkthrough_completed": True, "settings": {"bpm": 130}}
            )
            state.update_prefs({"walkthrough_completed": True})
            self.assertEqual(state.merged_settings()["preset"], "fast")
            self.assertEqual(state.merged_settings({"bpm": 145})["bpm"], 145)
            state.recent_charts.upsert(
                {
                    "id": "r1",
                    "sm_path": str(sm_path),
                    "song_dir": str(song_dir),
                    "audio_path": str(audio),
                }
            )
            boot = state.bootstrap_payload(token="abc")
            self.assertTrue(boot["prefs"]["walkthrough_completed"])
            self.assertEqual(boot["server_token"], "abc")
            self.assertEqual(len(boot["recent_charts"]), 1)
            self.assertIn("Hydrated", boot["recent_charts"][0]["sm_text"])
            self.assertIn("?token=abc", boot["recent_charts"][0]["cover_url"])

            state.set_token("xyz")
            self.assertIn("?token=xyz", state.media.media_url(audio))

            # Unsaved previews are recorded in Recent (distinct sm_path per preview)
            # and bounded to MAX_RECENT_CHARTS; saving upgrades in place.
            for idx in range(14):
                prev_sm = song_dir / f"prev_{idx}.sm"
                prev_sm.write_text(
                    f"#TITLE:Preview {idx};\n#BPMS:0=120;\n", encoding="utf-8"
                )
                state.record_chart(
                    {
                        "id": f"prev{idx}",
                        "title": f"Preview {idx}",
                        "sm_path": str(prev_sm),
                        "song_dir": str(song_dir),
                        "audio_path": str(audio),
                        "saved": False,
                    }
                )
            self.assertIsNone(state.recent_charts.get("prev0"))
            self.assertIsNotNone(state.get_chart("prev0"))
            self.assertIsNotNone(state.get_chart("prev13"))
            self.assertEqual(
                len(state.recent_charts.list()), desktop_state.MAX_RECENT_CHARTS
            )
            self.assertFalse(state.recent_charts.get("prev13")["saved"])

            # save_chart handles missing id, default folder mode, and standalone .sm.
            self.assertIsNone(state.save_chart("missing-id", str(tmp_p / "out")))
            saved_preview = state.save_chart("prev13", str(tmp_p / "exported_folder"))
            self.assertIsNotNone(saved_preview)
            self.assertTrue(saved_preview["saved"])
            self.assertTrue(state.recent_charts.get("prev13")["saved"])

            saved_flat = state.save_chart(
                "prev12", str(tmp_p / "exported_flat"), export_song_folder=False
            )
            self.assertIsNotNone(saved_flat)
            self.assertEqual(saved_flat["song_dir"], "")

            # hydrate_chart edge cases: empty fields, missing paths, precomputed
            # difficulties, and explicit #JACKET tag with path separator.
            empty_h = state.hydrate_chart({"id": "empty"})
            self.assertTrue(empty_h["saved"])
            self.assertNotIn("sm_text", empty_h)
            missing_h = state.hydrate_chart(
                {
                    "id": "missing",
                    "sm_path": str(tmp_p / "nope.sm"),
                    "audio_path": str(tmp_p / "nope.wav"),
                    "song_dir": str(tmp_p / "nope_dir"),
                }
            )
            self.assertNotIn("sm_text", missing_h)
            self.assertNotIn("audio_url", missing_h)

            pre_diffs = [{"name": "Hard", "meter": 8}]
            pre_h = state.hydrate_chart(
                {"id": "pre", "sm_path": str(sm_path), "difficulties": pre_diffs}
            )
            self.assertEqual(pre_h["difficulties"], pre_diffs)

            custom_jacket = song_dir / "custom_cover.png"
            custom_jacket.write_bytes(b"\x89PNG\r\n\x1a\ncustom")
            sm_path.write_text(
                "#TITLE:Hydrated;\n#JACKET:nested\\custom_cover.png;\n#BPMS:0=120;\n",
                encoding="utf-8",
            )
            tagged_h = state.hydrate_chart(
                {"id": "tagged", "sm_path": str(sm_path), "song_dir": str(song_dir)}
            )
            self.assertIn("?token=xyz", tagged_h["cover_url"])
            media_id = tagged_h["cover_url"].split("/api/media/")[1].split("?")[0]
            self.assertEqual(state.media.resolve(media_id), custom_jacket.resolve())

            # Atomic model-op token lifecycle ignores wrong release tokens.
            tok = state.try_acquire_model_op("remove")
            self.assertIsNotNone(tok)
            assert tok is not None
            self.assertTrue(state.is_model_op_active())
            self.assertIsNone(state.try_acquire_model_op("import"))
            state.release_model_op("wrong-token")
            self.assertTrue(state.is_model_op_active())
            state.release_model_op(tok)
            self.assertFalse(state.is_model_op_active())
            self.assertEqual(state.custom_model_paths(), ("", ""))

    def test_recent_charts_prune_remove_clear_and_session_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            keep_dir = tmp_p / "keep"
            stale_sm_dir = tmp_p / "stale_sm"
            stale_audio_dir = tmp_p / "stale_audio"
            for d in (keep_dir, stale_sm_dir, stale_audio_dir):
                d.mkdir()
            keep_audio = keep_dir / "keep.wav"
            _write_wav(keep_audio)
            keep_sm = keep_dir / "keep.sm"
            keep_sm.write_text("#TITLE:Keep;\n#BPMS:0=120;\n", encoding="utf-8")

            stale_sm = stale_sm_dir / "gone.sm"
            stale_sm_audio = stale_sm_dir / "gone.wav"
            _write_wav(stale_sm_audio)

            stale_audio_sm = stale_audio_dir / "only_sm.sm"
            stale_audio_sm.write_text("#TITLE:NoAudio;\n", encoding="utf-8")

            state = desktop_state.DesktopState(
                app_root=tmp_p, cache_dir=tmp_p / "cache", token="tok"
            )
            state.recent_charts.upsert(
                {
                    "id": "keep1",
                    "title": "Keep",
                    "sm_path": str(keep_sm),
                    "song_dir": str(keep_dir),
                    "audio_path": str(keep_audio),
                }
            )
            state.recent_charts.upsert(
                {
                    "id": "gone_sm",
                    "title": "Gone SM",
                    "sm_path": str(stale_sm),
                    "song_dir": str(stale_sm_dir),
                    "audio_path": str(stale_sm_audio),
                }
            )
            state.recent_charts.upsert(
                {
                    "id": "gone_audio",
                    "title": "Gone Audio",
                    "sm_path": str(stale_audio_sm),
                    "song_dir": str(stale_audio_dir),
                    "audio_path": str(stale_audio_dir / "deleted.wav"),
                }
            )

            # Bootstrap prunes missing entries and persists the cleaned list to disk.
            boot = state.bootstrap_payload(token="tok")
            self.assertEqual([c["id"] for c in boot["recent_charts"]], ["keep1"])
            reloaded = desktop_state.RecentChartsStore(cache_dir=tmp_p / "cache")
            self.assertEqual([c["id"] for c in reloaded.list()], ["keep1"])

            # remove_recent drops from history without deleting files, while preserving
            # in-session get_chart lookup for currently open charts.
            self.assertTrue(state.remove_recent("keep1"))
            self.assertFalse(state.remove_recent("keep1"))
            self.assertEqual(state.recent_charts.list(), [])
            self.assertTrue(keep_sm.is_file())
            self.assertTrue(keep_audio.is_file())
            self.assertIsNotNone(state.get_chart("keep1"))

            # Re-recording restores to recents; clear_recent clears all & preserves files.
            state.record_chart(
                {
                    "id": "keep1",
                    "title": "Keep",
                    "sm_path": str(keep_sm),
                    "song_dir": str(keep_dir),
                    "audio_path": str(keep_audio),
                }
            )
            self.assertEqual(state.clear_recent(), 1)
            self.assertEqual(state.clear_recent(), 0)
            self.assertEqual(state.recent_charts.list(), [])
            self.assertTrue(keep_sm.is_file())
            self.assertIsNotNone(state.get_chart("keep1"))

            # discard_chart removes from both recents and session caches.
            state.discard_chart("keep1")
            self.assertIsNone(state.get_chart("keep1"))

            # Edge cases for entry_exists_on_disk, clear(), and bounded _session_charts
            # (empty sm_path, OSError on disk check, FIFO eviction past 16,
            # and prune_missing_charts returning pruned IDs for stale session entries).
            self.assertFalse(desktop_state.RecentChartsStore.entry_exists_on_disk({}))
            with mock.patch.object(
                pathlib.Path,
                "is_file",
                autospec=True,
                side_effect=OSError("offline"),
            ):
                self.assertFalse(
                    desktop_state.RecentChartsStore.entry_exists_on_disk(
                        {"sm_path": str(keep_sm)}
                    )
                )
            self.assertEqual(state.recent_charts.clear(), 0)
            state.recent_charts.upsert({"id": "", "sm_path": str(keep_sm)})
            self.assertEqual(state.clear_recent(), 1)
            for idx in range(18):
                cid = f"sess{idx}"
                state.recent_charts.upsert(
                    {
                        "id": cid,
                        "sm_path": str(keep_sm)
                        if idx == 17
                        else str(tmp_p / f"gone{idx}.sm"),
                        "audio_path": str(keep_audio) if idx == 17 else "",
                    }
                )
                self.assertTrue(state.remove_recent(cid))
            self.assertIsNone(state.get_chart("sess0"))
            self.assertIsNotNone(state.get_chart("sess17"))
            remaining_recents, pruned_ids = state.prune_missing_charts()
            self.assertEqual(remaining_recents, [])
            self.assertIn("sess16", pruned_ids)
            self.assertNotIn("sess17", pruned_ids)
            self.assertIsNone(state.get_chart("sess16"))
            self.assertIsNotNone(state.get_chart("sess17"))

            # Batch items evicted past MAX_RECENT_CHARTS (12) remain discoverable
            # via _session_charts and QueueManager without resurrecting into Recent,
            # and prune_missing_charts also prunes deleted QueueManager items.
            for idx in range(14):
                b_dir = tmp_p / f"batch_{idx}"
                b_dir.mkdir()
                b_sm = b_dir / f"b{idx}.sm"
                b_sm.write_text(
                    f"#TITLE:Batch {idx};\n#BPMS:0=120;\n", encoding="utf-8"
                )
                state.record_chart(
                    {
                        "id": f"b{idx}",
                        "title": f"Batch {idx}",
                        "sm_path": str(b_sm),
                        "song_dir": str(b_dir),
                        "audio_path": str(keep_audio),
                    }
                )
            self.assertEqual(len(state.recent_charts.list()), 12)
            # b0 was evicted from Recent into _session_charts; get_chart still finds it.
            self.assertIsNotNone(state.get_chart("b0"))
            # Updating b0 does not resurrect it into recent_charts.
            state.update_chart_record(
                {
                    "id": "b0",
                    "title": "Batch 0 Edited",
                    "sm_path": str(tmp_p / "batch_0" / "b0.sm"),
                    "song_dir": str(tmp_p / "batch_0"),
                    "audio_path": str(keep_audio),
                }
            )
            self.assertNotIn("b0", [c["id"] for c in state.recent_charts.list()])

    def test_lazy_getattr_unknown_attribute_raises(self) -> None:
        self.assertIsNotNone(desktop_state.__getattr__("sm_media"))
        with self.assertRaises(AttributeError):
            _ = desktop_state.__getattr__("not_a_symbol")
        self.assertEqual(
            desktop_state.normalize_run_mode("", offline_installed=False), "online"
        )
        self.assertEqual(
            desktop_state.normalize_run_mode("", offline_installed=True), "offline"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            st = desktop_state.DesktopState(
                app_root=tmp_p, cache_dir=tmp_p / "cache", token="tok"
            )
            with mock.patch.dict(
                os.environ, {"STEPCOVNET_CLOUD_API_URL": "http://not-allowed.example"}
            ):
                bp = st.bootstrap_payload(token="tok")
            self.assertEqual(bp["cloud_api_url"], "https://stepcov.net")

    def test_submodule_direct_api_and_facade_parity(self) -> None:
        self.assertIs(desktop_state.ALL_DIFFICULTIES, state_prefs.ALL_DIFFICULTIES)
        self.assertEqual(desktop_state.PREFS_FILENAME, state_prefs.PREFS_FILENAME)
        self.assertIs(desktop_state.DesktopPrefs, state_prefs.DesktopPrefs)
        self.assertIs(desktop_state.DesktopSettings, state_prefs.DesktopSettings)
        self.assertIs(desktop_state.load_prefs, state_prefs.load_prefs)
        self.assertIs(desktop_state.save_prefs, state_prefs.save_prefs)
        self.assertIs(
            desktop_state.normalize_difficulties, state_prefs.normalize_difficulties
        )
        self.assertIs(desktop_state.normalize_run_mode, state_prefs.normalize_run_mode)
        self.assertIs(
            desktop_state.select_default_preset, state_prefs.select_default_preset
        )
        self.assertEqual(desktop_state.MAX_RECENT_CHARTS, state_media.MAX_RECENT_CHARTS)
        self.assertEqual(desktop_state.RECENT_FILENAME, state_media.RECENT_FILENAME)
        self.assertIs(desktop_state.MediaRegistry, state_media.MediaRegistry)
        self.assertIs(desktop_state.RecentChartsStore, state_media.RecentChartsStore)
        self.assertIs(desktop_state.inspect_track, state_media.inspect_track)
        self.assertIs(desktop_state.sm_media, state_media.require_sm_media())


if __name__ == "__main__":
    unittest.main()
