from __future__ import annotations

import base64
import pathlib
import struct
import tempfile
import unittest
from unittest import mock

import numpy as np

from stepcovnet import beat_tracking, generator
from stepcovnet.core import audio_metadata
from stepcovnet.dataset_prep import simfile_parser
from stepcovnet.generator import cli as generate_script
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.models.baselines import itgpt as itgpt_models
from stepcovnet.stage2 import config as sel_config
from stepcovnet.stage2 import constants as sel_constants
from stepcovnet.stage2 import models as sel_models
from tests.core import _audio_metadata_test_helpers as _h


class AudioMetadataReaderTest(unittest.TestCase):
    def test_id3v23_utf16_genre_and_apic_cover(self) -> None:
        title_utf16 = b"\x01" + "Starlight; Mix".encode("utf-16")
        subtitle_utf8 = b"\x03" + b"Extended Edit"
        artist_latin = b"\x00" + b"DJ Step"
        genre_num = b"\x00" + b"(52)"  # Electronic
        apic_back = b"\x00image/png\x00\x04back\x00" + _h._FAKE_PNG
        apic_front = b"\x00image/jpeg\x00\x03front\x00" + _h._FAKE_JPEG

        raw = _h._build_id3v2_tag(
            [
                ("TIT2", title_utf16),
                ("TIT3", subtitle_utf8),
                ("TPE1", artist_latin),
                ("TCON", genre_num),
                ("APIC", apic_back),
                ("APIC", apic_front),
            ],
            version_major=3,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            mp3 = pathlib.Path(tmpdir) / "track.mp3"
            mp3.write_bytes(raw + b"\xff\xfb\x90\x00" + b"\x00" * 64)
            meta = audio_metadata.read_audio_metadata(mp3)

        self.assertEqual(meta.title, "Starlight; Mix")
        self.assertEqual(meta.subtitle, "Extended Edit")
        self.assertEqual(meta.artist, "DJ Step")
        self.assertEqual(meta.genre, "Electronic")
        self.assertEqual(meta.cover_art_bytes, _h._FAKE_JPEG)
        self.assertEqual(meta.cover_art_ext, ".jpg")

    def test_id3v24_syncsafe_and_id3v1_fallback(self) -> None:
        raw_v24 = _h._build_id3v2_tag(
            [
                ("TIT2", b"\x03Neon Pulse"),
                ("TPE2", b"\x03Synth Artist"),
                ("TCON", b"\x03(18)Hardcore"),
                ("APIC", b"\x03image/png\x00\x03\x00" + _h._FAKE_PNG),
            ],
            version_major=4,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            mp3_v24 = pathlib.Path(tmpdir) / "v24.mp3"
            mp3_v24.write_bytes(raw_v24 + b"\x00" * 32)
            meta = audio_metadata.read_audio_metadata(mp3_v24)
            self.assertEqual(meta.title, "Neon Pulse")
            self.assertEqual(meta.artist, "Synth Artist")
            self.assertEqual(meta.genre, "Hardcore")
            self.assertEqual(meta.cover_art_ext, ".png")
            self.assertEqual(meta.cover_art_bytes, _h._FAKE_PNG)

            # Pure ID3v1 fallback (no ID3v2 header).
            mp3_v1 = pathlib.Path(tmpdir) / "v1.mp3"
            v1_trailer = (
                b"TAG"
                + b"Oldschool Track".ljust(30, b"\x00")
                + b"Retro Artist".ljust(30, b"\x00")
                + b"Album".ljust(30, b"\x00")
                + b"1999"
                + b"Comment".ljust(30, b"\x00")
                + bytes([3])  # Dance
            )
            mp3_v1.write_bytes(b"\xff\xfb\x90\x00" + b"\x00" * 64 + v1_trailer)
            meta_v1 = audio_metadata.read_audio_metadata(mp3_v1)
            self.assertEqual(meta_v1.title, "Oldschool Track")
            self.assertEqual(meta_v1.artist, "Retro Artist")
            self.assertEqual(meta_v1.genre, "Dance")

    def test_flac_vorbis_comment_and_picture(self) -> None:
        vc = _h._build_vorbis_comment_payload(
            [
                "TITLE=Lossless Anthem",
                "SUBTITLE=VIP",
                "ARTIST=FLAC Producer",
                "GENRE=Drum & Bass",
            ]
        )
        pic = _h._build_flac_picture_payload(_h._FAKE_PNG, mime="image/png", pic_type=3)
        block_vc = bytes([4]) + len(vc).to_bytes(3, "big") + vc
        block_pic = bytes([0x80 | 6]) + len(pic).to_bytes(3, "big") + pic

        with tempfile.TemporaryDirectory() as tmpdir:
            flac = pathlib.Path(tmpdir) / "song.flac"
            flac.write_bytes(b"fLaC" + block_vc + block_pic)
            meta = audio_metadata.read_audio_metadata(flac)

        self.assertEqual(meta.title, "Lossless Anthem")
        self.assertEqual(meta.subtitle, "VIP")
        self.assertEqual(meta.artist, "FLAC Producer")
        self.assertEqual(meta.genre, "Drum & Bass")
        self.assertEqual(meta.cover_art_ext, ".png")
        self.assertEqual(meta.cover_art_bytes, _h._FAKE_PNG)

    def test_ogg_vorbis_comments_and_base64_picture(self) -> None:
        pic_b64 = base64.b64encode(
            _h._build_flac_picture_payload(_h._FAKE_JPEG, mime="image/jpeg", pic_type=3)
        ).decode("ascii")
        comment_pkt = b"\x03vorbis" + _h._build_vorbis_comment_payload(
            [
                "TITLE=Ogg Groove",
                "ARTIST=Vorbis Crew",
                "GENRE=House",
                f"METADATA_BLOCK_PICTURE={pic_b64}",
            ]
        )
        id_pkt = b"\x01vorbis" + b"\x00" * 23
        ogg_bytes = _h._build_ogg_page(id_pkt, page_seq=0) + _h._build_ogg_page(
            comment_pkt, page_seq=1
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ogg = pathlib.Path(tmpdir) / "song.ogg"
            ogg.write_bytes(ogg_bytes)
            meta = audio_metadata.read_audio_metadata(ogg)

        self.assertEqual(meta.title, "Ogg Groove")
        self.assertEqual(meta.artist, "Vorbis Crew")
        self.assertEqual(meta.genre, "House")
        self.assertEqual(meta.cover_art_ext, ".jpg")
        self.assertEqual(meta.cover_art_bytes, _h._FAKE_JPEG)

    def test_mp4_ilst_tags_and_cover_art(self) -> None:
        def data_atom(payload: bytes) -> bytes:
            return _h._build_mp4_atom(
                b"data", b"\x00\x00\x00\x01\x00\x00\x00\x00" + payload
            )

        ilst = _h._build_mp4_atom(
            b"ilst",
            _h._build_mp4_atom(b"\xa9nam", data_atom(b"M4A Hit"))
            + _h._build_mp4_atom(b"\xa9ART", data_atom(b"AAC Singer"))
            + _h._build_mp4_atom(b"\xa9gen", data_atom(b"Pop"))
            + _h._build_mp4_atom(b"covr", data_atom(_h._FAKE_JPEG)),
        )
        meta_atom = _h._build_mp4_atom(b"meta", b"\x00\x00\x00\x00" + ilst)
        udta = _h._build_mp4_atom(b"udta", meta_atom)
        moov = _h._build_mp4_atom(b"moov", udta)
        ftyp = _h._build_mp4_atom(b"ftyp", b"M4A \x00\x00\x00\x00M4A ")

        with tempfile.TemporaryDirectory() as tmpdir:
            m4a = pathlib.Path(tmpdir) / "song.m4a"
            m4a.write_bytes(ftyp + moov)
            meta = audio_metadata.read_audio_metadata(m4a)

        self.assertEqual(meta.title, "M4A Hit")
        self.assertEqual(meta.artist, "AAC Singer")
        self.assertEqual(meta.genre, "Pop")
        self.assertEqual(meta.cover_art_ext, ".jpg")
        self.assertEqual(meta.cover_art_bytes, _h._FAKE_JPEG)

    def test_wav_list_info_tags_and_corrupt_files_safe(self) -> None:
        def subchunk(cid: bytes, text: bytes) -> bytes:
            padded = text + (b"\x00" if len(text) % 2 else b"")
            return cid + struct.pack("<I", len(text)) + padded

        info_body = (
            b"INFO"
            + subchunk(b"INAM", b"Wave Beat\x00")
            + subchunk(b"IART", b"PCM Artist\x00")
            + subchunk(b"IGNR", b"Techno\x00")
        )
        list_chunk = b"LIST" + struct.pack("<I", len(info_body)) + info_body
        riff = b"RIFF" + struct.pack("<I", 4 + len(list_chunk)) + b"WAVE" + list_chunk

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            wav = tmp / "song.wav"
            wav.write_bytes(riff)
            meta = audio_metadata.read_audio_metadata(wav)
            self.assertEqual(meta.title, "Wave Beat")
            self.assertEqual(meta.artist, "PCM Artist")
            self.assertEqual(meta.genre, "Techno")

            # Missing or corrupt files never raise.
            self.assertEqual(
                audio_metadata.read_audio_metadata(tmp / "missing.mp3"),
                audio_metadata.AudioMetadata(),
            )
            bad = tmp / "corrupt.mp3"
            bad.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x10TRUNC")
            self.assertEqual(
                audio_metadata.read_audio_metadata(bad),
                audio_metadata.AudioMetadata(),
            )

    def test_generator_auto_metadata_displaybpm_jacket_export_and_cli(self) -> None:
        raw_mp3 = _h._build_id3v2_tag(
            [
                ("TIT2", b"\x03Auto; Title"),
                ("TIT3", b"\x03Radio Mix"),
                ("TPE1", b"\x03Auto Artist"),
                ("TCON", b"\x03Eurodance"),
                ("APIC", b"\x00image/jpeg\x00\x03\x00" + _h._FAKE_JPEG),
            ],
            version_major=3,
        )
        onset_model = itgpt_models.build_itgpt_placement_model(
            d_model=16, n_heads=2, n_enc_layers=1, dropout_rate=0.0, max_beats=32
        ).eval()
        exp = sel_config.SelectionExperimentConfig(
            dataset=sel_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
                context_len=8,
            ),
            model=sel_config.SelectionModelConfig(
                model_type=sel_constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                dropout_rate=0.0,
                use_abs_pos=False,
            ),
            run=sel_config.SelectionRunConfig(),
        )
        arrow_model = generator.SelectionArrowModelWrapper(
            model=sel_models.build_selection_model(exp).eval(), experiment=exp
        )
        fake_onsets = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        fake_grid = beat_tracking.BeatGrid(
            beat_times=fake_onsets,
            downbeat_times=np.array([0.5], dtype=np.float64),
            bpm=132.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            mp3 = tmp / "raw_track.mp3"
            mp3.write_bytes(raw_mp3 + b"\x00" * 64)

            with (
                mock.patch.object(
                    stage1_inference,
                    "predict_itgpt_onsets_from_audio",
                    return_value=(fake_onsets, fake_grid),
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "safe_estimate_sample_preview",
                    return_value=(30.0, 15.0),
                    autospec=True,
                ),
            ):
                # Omitting song_title auto-resolves from the MP3's TIT2 tag!
                out = generator.generate_output_data(
                    audio_path=str(mp3),
                    bpm=132,
                    onset_model=onset_model,
                    arrow_model=arrow_model,
                )

            self.assertEqual(out.title, "Auto; Title")
            self.assertEqual(out.subtitle, "Radio Mix")
            self.assertEqual(out.artist, "Auto Artist")
            self.assertEqual(out.genre, "Eurodance")
            self.assertEqual(out.cover_art_bytes, _h._FAKE_JPEG)
            self.assertEqual(out.cover_art_ext, ".jpg")
            self.assertEqual((out.sample_start, out.sample_length), (30.0, 15.0))

            exported = generator.export_stepmania_song_folder(
                out,
                audio_path=mp3,
                output_dir=tmp / "pack",
            )
            self.assertIsNotNone(exported.jacket_path)
            assert exported.jacket_path is not None
            self.assertTrue(exported.jacket_path.is_file())
            self.assertEqual(exported.jacket_path.name, "jacket.jpg")
            self.assertEqual(exported.jacket_path.read_bytes(), _h._FAKE_JPEG)

            sm_text = exported.sm_path.read_text(encoding="utf-8")
            # Semicolon in title sanitized to comma so .sm syntax stays valid!
            self.assertIn("#TITLE:Auto, Title;", sm_text)
            self.assertIn("#SUBTITLE:Radio Mix;", sm_text)
            self.assertIn("#ARTIST:Auto Artist;", sm_text)
            self.assertIn("#GENRE:Eurodance;", sm_text)
            self.assertIn("#JACKET:jacket.jpg;", sm_text)
            self.assertIn("#DISPLAYBPM:132.000;", sm_text)
            parsed = simfile_parser.parse_simfile_text(sm_text)
            self.assertEqual(parsed.properties["TITLE"], "Auto, Title")
            self.assertEqual(parsed.properties["ARTIST"], "Auto Artist")
            self.assertEqual(parsed.properties["GENRE"], "Eurodance")
            self.assertEqual(parsed.properties["JACKET"], "jacket.jpg")
            self.assertEqual(parsed.properties["DISPLAYBPM"], "132.000")

            # Variable-tempo grid emits min:max #DISPLAYBPM range.
            var_beats = np.concatenate(
                [
                    np.arange(0.0, 12.0, 0.5, dtype=np.float64),  # 120 BPM
                    12.0 + np.arange(0.0, 9.6, 0.4, dtype=np.float64),  # 150 BPM
                ]
            )
            var_grid = beat_tracking.BeatGrid(
                beat_times=var_beats,
                downbeat_times=var_beats[::4],
                bpm=135.0,
                tracker=beat_tracking.TRACKER_BEAT_THIS,
            )
            var_out = generator.OutputData(
                title="Tempo Shift",
                bpm=135,
                notes={"Challenge": [("0.0", "1000"), ("12.0", "0001")]},
                beat_grid=var_grid,
            )
            var_sm = var_out.generate_sm_output(music_filename="var.ogg")
            self.assertIn("#DISPLAYBPM:120.000:150.000;", var_sm)

        # CLI allows omitting --song_title.
        parsed_cli = generate_script.PARSER.parse_args(
            ["--audio_path", "song.mp3", "--output_dir", "out_pack"]
        )
        self.assertEqual(parsed_cli.song_title, "")

    def test_detect_image_extension_all_magic_and_mime_branches(self) -> None:
        self.assertEqual(audio_metadata.detect_image_extension(b"x"), "")
        self.assertEqual(
            audio_metadata.detect_image_extension(b"RIFF1234WEBPxxxx"), ".webp"
        )
        self.assertEqual(audio_metadata.detect_image_extension(b"GIF89a"), ".gif")
        self.assertEqual(audio_metadata.detect_image_extension(b"1234", "jpg"), ".jpg")
        self.assertEqual(
            audio_metadata.detect_image_extension(b"1234", "image/png"), ".png"
        )
        self.assertEqual(
            audio_metadata.detect_image_extension(b"1234", "image/webp"), ".webp"
        )
        self.assertEqual(
            audio_metadata.detect_image_extension(b"1234", "image/gif"), ".gif"
        )
        self.assertEqual(
            audio_metadata.detect_image_extension(b"1234", "application/octet-stream"),
            "",
        )

    def test_id3_edge_versions_encodings_flags_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)

            # Genre edge cases via ID3v2.3 TCON frames.
            for raw_g, expected in (
                (b"\x00", ""),
                (b"\x00(17)", "Rock"),
                (b"\x00(999)", ""),
                (b"\x003", "Dance"),
                (b"\x00999", "999"),
            ):
                p = tmp / f"g_{len(raw_g)}_{expected or 'e'}.mp3"
                p.write_bytes(_h._build_id3v2_tag([("TCON", raw_g)], version_major=3))
                self.assertEqual(audio_metadata.read_audio_metadata(p).genre, expected)

            # ID3v2.2 frames including PIC (UTF-16 terminated desc and invalid enc).
            pic_v22 = (
                b"\x01jpg\x03" + "d".encode("utf-16-le") + b"\x00\x00" + _h._FAKE_JPEG
            )
            tt2 = b"\x02" + "V22 Title".encode("utf-16-be")
            tt3 = b"\x09UnknownEnc"
            v22_body = bytearray()
            for fid, pay in (
                (b"TT2", tt2),
                (b"TT3", tt3),
                (b"PIC", pic_v22),
                (b"PIC", b"\x00bad"),
            ):
                v22_body.extend(fid + len(pay).to_bytes(3, "big") + pay)
            # Trailing padding NUL stops parser cleanly.
            v22_body.append(0)
            v22 = (
                b"ID3\x02\x00\x80"
                + _h._encode_syncsafe_u32(len(v22_body))
                + bytes(v22_body)
            )
            p_v22 = tmp / "v22.mp3"
            p_v22.write_bytes(v22)
            m22 = audio_metadata.read_audio_metadata(p_v22)
            self.assertEqual(m22.title, "V22 Title")
            self.assertEqual(m22.subtitle, "UnknownEnc")
            self.assertEqual(m22.cover_art_ext, ".jpg")

            # ID3v2.2 truncated frame header exits cleanly.
            p_v22_short = tmp / "v22_short.mp3"
            p_v22_short.write_bytes(
                b"ID3\x02\x00\x00" + _h._encode_syncsafe_u32(3) + b"TT2"
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(p_v22_short),
                audio_metadata.AudioMetadata(),
            )

            # ID3v2.3 extended header + truncated frame header + bad APIC.
            ext_v23 = struct.pack(">I", 4) + b"\x00\x00\x00\x00"
            tit2_frame = b"TIT2" + struct.pack(">I", 4) + b"\x00\x00\x03Hi!"
            bad_apic1 = b"APIC" + struct.pack(">I", 8) + b"\x00\x00\x00no_nul!!"
            bad_apic2 = (
                b"APIC"
                + struct.pack(">I", 12)
                + b"\x00\x00\x00\x00\x03\x00"
                + b"noimage"
            )
            body_v23 = ext_v23 + tit2_frame + bad_apic1 + bad_apic2 + b"TIT"
            p_v23 = tmp / "v23_ext.mp3"
            p_v23.write_bytes(
                b"ID3\x03\x00\x40" + _h._encode_syncsafe_u32(len(body_v23)) + body_v23
            )
            self.assertEqual(audio_metadata.read_audio_metadata(p_v23).title, "Hi!")

            # ID3v2.4 extended header, per-frame unsync, data-length indicator,
            # and UTF-16 unterminated text.
            ext_v24 = _h._encode_syncsafe_u32(6) + b"\x00\x00"
            pay_v24 = b"\x00\x00\x00\x03\x03Hi\xff\x00!"
            fr_v24 = (
                b"TIT2" + _h._encode_syncsafe_u32(len(pay_v24)) + b"\x00\x03" + pay_v24
            )
            apic_unterm = b"\x01image/png\x00\x03" + b"ab"
            fr_apic = (
                b"APIC"
                + _h._encode_syncsafe_u32(len(apic_unterm))
                + b"\x00\x00"
                + apic_unterm
            )
            body_v24 = ext_v24 + fr_v24 + fr_apic
            p_v24 = tmp / "v24_ext.mp3"
            p_v24.write_bytes(
                b"ID3\x04\x00\x40" + _h._encode_syncsafe_u32(len(body_v24)) + body_v24
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(p_v24).title, "Hi\ufffd!"
            )

            # Unsupported ID3v2 major version, tiny file, and invalid ID3v1 trailer.
            p_v25 = tmp / "v25.mp3"
            p_v25.write_bytes(b"ID3\x05\x00\x00\x00\x00\x00\x00")
            self.assertEqual(
                audio_metadata.read_audio_metadata(p_v25),
                audio_metadata.AudioMetadata(),
            )
            p_tiny = tmp / "tiny.bin"
            p_tiny.write_bytes(b"ID")
            self.assertEqual(
                audio_metadata.read_audio_metadata(p_tiny),
                audio_metadata.AudioMetadata(),
            )
            p_no_v1 = tmp / "no_v1.mp3"
            p_no_v1.write_bytes(b"\x00" * 160)
            self.assertEqual(
                audio_metadata.read_audio_metadata(p_no_v1),
                audio_metadata.AudioMetadata(),
            )

            # OSError during header/ID3 read returns empty AudioMetadata cleanly.
            with mock.patch.object(
                pathlib.Path, "open", side_effect=OSError("boom"), autospec=True
            ):
                self.assertEqual(
                    audio_metadata.read_audio_metadata(p_no_v1),
                    audio_metadata.AudioMetadata(),
                )


if __name__ == "__main__":
    unittest.main()
