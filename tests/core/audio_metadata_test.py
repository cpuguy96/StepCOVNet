from __future__ import annotations

import base64
import pathlib
import struct
import sys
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

_FAKE_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01"
_FAKE_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"


def _encode_syncsafe_u32(val: int) -> bytes:
    return bytes(
        [
            (val >> 21) & 0x7F,
            (val >> 14) & 0x7F,
            (val >> 7) & 0x7F,
            val & 0x7F,
        ]
    )


def _build_id3v2_tag(
    frames: list[tuple[str, bytes]], *, version_major: int = 3
) -> bytes:
    body = bytearray()
    for frame_id, payload in frames:
        size_bytes = (
            _encode_syncsafe_u32(len(payload))
            if version_major == 4
            else struct.pack(">I", len(payload))
        )
        body.extend(frame_id.encode("latin-1"))
        body.extend(size_bytes)
        body.extend(b"\x00\x00")
        body.extend(payload)
    header = b"ID3" + bytes([version_major, 0, 0]) + _encode_syncsafe_u32(len(body))
    return header + bytes(body)


def _build_flac_picture_payload(
    img_bytes: bytes, *, mime: str, pic_type: int = 3
) -> bytes:
    mime_b = mime.encode("latin-1")
    return (
        struct.pack(">II", pic_type, len(mime_b))
        + mime_b
        + struct.pack(">I", 0)
        + struct.pack(">IIII", 100, 100, 24, 0)
        + struct.pack(">I", len(img_bytes))
        + img_bytes
    )


def _build_vorbis_comment_payload(comments: list[str]) -> bytes:
    vendor = b"stepcovnet-test"
    out = bytearray(struct.pack("<I", len(vendor)) + vendor)
    out.extend(struct.pack("<I", len(comments)))
    for c in comments:
        cb = c.encode("utf-8")
        out.extend(struct.pack("<I", len(cb)) + cb)
    return bytes(out)


def _build_ogg_page(packet: bytes, *, page_seq: int) -> bytes:
    segs: list[int] = []
    rem = len(packet)
    while rem >= 255:
        segs.append(255)
        rem -= 255
    segs.append(rem)
    header = (
        b"OggS"
        + b"\x00\x00"
        + struct.pack("<Q", 0)
        + struct.pack("<I", 1)
        + struct.pack("<I", page_seq)
        + struct.pack("<I", 0)
        + bytes([len(segs)])
        + bytes(segs)
    )
    return header + packet


def _build_mp4_atom(atom_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + atom_type + payload


class AudioMetadataReaderTest(unittest.TestCase):
    def test_id3v23_utf16_genre_and_apic_cover(self) -> None:
        title_utf16 = b"\x01" + "Starlight; Mix".encode("utf-16")
        subtitle_utf8 = b"\x03" + b"Extended Edit"
        artist_latin = b"\x00" + b"DJ Step"
        genre_num = b"\x00" + b"(52)"  # Electronic
        apic_back = b"\x00image/png\x00\x04back\x00" + _FAKE_PNG
        apic_front = b"\x00image/jpeg\x00\x03front\x00" + _FAKE_JPEG

        raw = _build_id3v2_tag(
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
        self.assertEqual(meta.cover_art_bytes, _FAKE_JPEG)
        self.assertEqual(meta.cover_art_ext, ".jpg")

    def test_id3v24_syncsafe_and_id3v1_fallback(self) -> None:
        raw_v24 = _build_id3v2_tag(
            [
                ("TIT2", b"\x03Neon Pulse"),
                ("TPE2", b"\x03Synth Artist"),
                ("TCON", b"\x03(18)Hardcore"),
                ("APIC", b"\x03image/png\x00\x03\x00" + _FAKE_PNG),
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
            self.assertEqual(meta.cover_art_bytes, _FAKE_PNG)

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
        vc = _build_vorbis_comment_payload(
            [
                "TITLE=Lossless Anthem",
                "SUBTITLE=VIP",
                "ARTIST=FLAC Producer",
                "GENRE=Drum & Bass",
            ]
        )
        pic = _build_flac_picture_payload(_FAKE_PNG, mime="image/png", pic_type=3)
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
        self.assertEqual(meta.cover_art_bytes, _FAKE_PNG)

    def test_ogg_vorbis_comments_and_base64_picture(self) -> None:
        pic_b64 = base64.b64encode(
            _build_flac_picture_payload(_FAKE_JPEG, mime="image/jpeg", pic_type=3)
        ).decode("ascii")
        comment_pkt = b"\x03vorbis" + _build_vorbis_comment_payload(
            [
                "TITLE=Ogg Groove",
                "ARTIST=Vorbis Crew",
                "GENRE=House",
                f"METADATA_BLOCK_PICTURE={pic_b64}",
            ]
        )
        id_pkt = b"\x01vorbis" + b"\x00" * 23
        ogg_bytes = _build_ogg_page(id_pkt, page_seq=0) + _build_ogg_page(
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
        self.assertEqual(meta.cover_art_bytes, _FAKE_JPEG)

    def test_mp4_ilst_tags_and_cover_art(self) -> None:
        def data_atom(payload: bytes) -> bytes:
            return _build_mp4_atom(
                b"data", b"\x00\x00\x00\x01\x00\x00\x00\x00" + payload
            )

        ilst = _build_mp4_atom(
            b"ilst",
            _build_mp4_atom(b"\xa9nam", data_atom(b"M4A Hit"))
            + _build_mp4_atom(b"\xa9ART", data_atom(b"AAC Singer"))
            + _build_mp4_atom(b"\xa9gen", data_atom(b"Pop"))
            + _build_mp4_atom(b"covr", data_atom(_FAKE_JPEG)),
        )
        meta_atom = _build_mp4_atom(b"meta", b"\x00\x00\x00\x00" + ilst)
        udta = _build_mp4_atom(b"udta", meta_atom)
        moov = _build_mp4_atom(b"moov", udta)
        ftyp = _build_mp4_atom(b"ftyp", b"M4A \x00\x00\x00\x00M4A ")

        with tempfile.TemporaryDirectory() as tmpdir:
            m4a = pathlib.Path(tmpdir) / "song.m4a"
            m4a.write_bytes(ftyp + moov)
            meta = audio_metadata.read_audio_metadata(m4a)

        self.assertEqual(meta.title, "M4A Hit")
        self.assertEqual(meta.artist, "AAC Singer")
        self.assertEqual(meta.genre, "Pop")
        self.assertEqual(meta.cover_art_ext, ".jpg")
        self.assertEqual(meta.cover_art_bytes, _FAKE_JPEG)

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
        raw_mp3 = _build_id3v2_tag(
            [
                ("TIT2", b"\x03Auto; Title"),
                ("TIT3", b"\x03Radio Mix"),
                ("TPE1", b"\x03Auto Artist"),
                ("TCON", b"\x03Eurodance"),
                ("APIC", b"\x00image/jpeg\x00\x03\x00" + _FAKE_JPEG),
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
                    "_safe_estimate_sample_preview",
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
            self.assertEqual(out.cover_art_bytes, _FAKE_JPEG)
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
            self.assertEqual(exported.jacket_path.read_bytes(), _FAKE_JPEG)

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
                p.write_bytes(_build_id3v2_tag([("TCON", raw_g)], version_major=3))
                self.assertEqual(audio_metadata.read_audio_metadata(p).genre, expected)

            # ID3v2.2 frames including PIC (with UTF-16 terminated desc and invalid enc).
            pic_v22 = (
                b"\x01jpg\x03" + "d".encode("utf-16-le") + b"\x00\x00" + _FAKE_JPEG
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
                + _encode_syncsafe_u32(len(v22_body))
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
                b"ID3\x02\x00\x00" + _encode_syncsafe_u32(3) + b"TT2"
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
                b"ID3\x03\x00\x40" + _encode_syncsafe_u32(len(body_v23)) + body_v23
            )
            self.assertEqual(audio_metadata.read_audio_metadata(p_v23).title, "Hi!")

            # ID3v2.4 extended header + per-frame unsync + data-length indicator + UTF-16 unterminated.
            ext_v24 = _encode_syncsafe_u32(6) + b"\x00\x00"
            pay_v24 = b"\x00\x00\x00\x03\x03Hi\xff\x00!"
            fr_v24 = (
                b"TIT2" + _encode_syncsafe_u32(len(pay_v24)) + b"\x00\x03" + pay_v24
            )
            apic_unterm = b"\x01image/png\x00\x03" + b"ab"
            fr_apic = (
                b"APIC"
                + _encode_syncsafe_u32(len(apic_unterm))
                + b"\x00\x00"
                + apic_unterm
            )
            body_v24 = ext_v24 + fr_v24 + fr_apic
            p_v24 = tmp / "v24_ext.mp3"
            p_v24.write_bytes(
                b"ID3\x04\x00\x40" + _encode_syncsafe_u32(len(body_v24)) + body_v24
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

    def test_flac_ogg_mp4_and_wav_edge_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)

            # FLAC with skipped block, bad picture payloads, malformed vorbis comments, and vc embedded art.
            vc_b64 = base64.b64encode(
                _build_flac_picture_payload(_FAKE_JPEG, mime="image/jpeg", pic_type=3)
            ).decode("ascii")
            vc_raw = _build_vorbis_comment_block_with_edges(
                [
                    "NO_EQUALS",
                    "TITLE=Flac Edge",
                    "EMPTY=   ",
                    f"METADATA_BLOCK_PICTURE={vc_b64}",
                ]
            )
            pad_block = bytes([1]) + (4).to_bytes(3, "big") + b"\x00\x00\x00\x00"
            vc_block = bytes([4]) + len(vc_raw).to_bytes(3, "big") + vc_raw
            short_pic = bytes([6]) + (8).to_bytes(3, "big") + b"\x00" * 8
            bad_mime_pic = struct.pack(">II", 3, 999) + b"\x00" * 30
            bad_mime_blk = (
                bytes([6]) + len(bad_mime_pic).to_bytes(3, "big") + bad_mime_pic
            )
            bad_desc_pic = (
                struct.pack(">II", 3, 0) + struct.pack(">I", 99) + b"\x00" * 24
            )
            bad_desc_blk = (
                bytes([6]) + len(bad_desc_pic).to_bytes(3, "big") + bad_desc_pic
            )
            zero_img_pic = _build_flac_picture_payload(
                b"", mime="image/png", pic_type=3
            )
            zero_img_blk = (
                bytes([6]) + len(zero_img_pic).to_bytes(3, "big") + zero_img_pic
            )
            unknown_ext_pic = _build_flac_picture_payload(
                b"xxxx", mime="image/bmp", pic_type=3
            )
            unknown_ext_blk = (
                bytes([6]) + len(unknown_ext_pic).to_bytes(3, "big") + unknown_ext_pic
            )
            good_pic = _build_flac_picture_payload(
                _FAKE_PNG, mime="image/png", pic_type=3
            )
            good_pic_blk = (
                bytes([0x80 | 6]) + len(good_pic).to_bytes(3, "big") + good_pic
            )
            flac = tmp / "edge.flac"
            flac.write_bytes(
                b"fLaC"
                + pad_block
                + vc_block
                + short_pic
                + bad_mime_blk
                + bad_desc_blk
                + zero_img_blk
                + unknown_ext_blk
                + good_pic_blk
            )
            m_flac = audio_metadata.read_audio_metadata(flac)
            self.assertEqual(m_flac.title, "Flac Edge")
            self.assertEqual(m_flac.cover_art_ext, ".jpg")

            # Truncated FLAC header & bad OGG / Opus streams.
            flac_short = tmp / "short.flac"
            flac_short.write_bytes(b"fLaC\x04\x00")
            self.assertEqual(
                audio_metadata.read_audio_metadata(flac_short),
                audio_metadata.AudioMetadata(),
            )
            opus_pkt = b"OpusTags" + _build_vorbis_comment_payload(["TITLE=Opus Song"])
            ogg_opus = tmp / "song.opus"
            ogg_opus.write_bytes(
                _build_ogg_page(b"OpusHead" + b"\x00" * 10, page_seq=0)
                + _build_ogg_page(opus_pkt, page_seq=1)
                + _build_ogg_page(b"extra", page_seq=2)
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(ogg_opus).title, "Opus Song"
            )

            for name, content in (
                ("bad_magic.ogg", b"OggS" + b"\x00" * 30 + b"NOTO"),
                ("trunc_seg.ogg", b"OggS" + b"\x00" * 22 + bytes([20])),
                ("trunc_body.ogg", b"OggS" + b"\x00" * 22 + bytes([1, 200]) + b"x"),
                ("no_comment.ogg", _build_ogg_page(b"\x01other", page_seq=0)),
            ):
                p = tmp / name
                p.write_bytes(content)
                self.assertEqual(
                    audio_metadata.read_audio_metadata(p),
                    audio_metadata.AudioMetadata(),
                )

            # MP4 with aART, non-data subatom, size==0 atom, extended size==1 atom, and large-file scan.
            def data_atom(payload: bytes) -> bytes:
                return _build_mp4_atom(
                    b"data", b"\x00\x00\x00\x01\x00\x00\x00\x00" + payload
                )

            ilst_body = (
                _build_mp4_atom(
                    b"aART", _build_mp4_atom(b"skip", b"123") + data_atom(b"Album A")
                )
                + _build_mp4_atom(b"covr", data_atom(b"notimg"))
                + _build_mp4_atom(b"free", b"")
            )
            meta_atom = _build_mp4_atom(
                b"meta", b"\x00\x00\x00\x00" + _build_mp4_atom(b"ilst", ilst_body)
            )
            moov_body = _build_mp4_atom(b"udta", meta_atom)
            moov_ext = (
                struct.pack(">I", 1)
                + b"moov"
                + struct.pack(">Q", 16 + len(moov_body))
                + moov_body
            )
            ftyp = _build_mp4_atom(b"ftyp", b"M4A \x00\x00\x00\x00M4A ")
            m4a = tmp / "edge.m4a"
            m4a.write_bytes(ftyp + moov_ext)
            self.assertEqual(audio_metadata.read_audio_metadata(m4a).artist, "Album A")

            # MP4 missing ilst + truncated extended size.
            m4a_empty = tmp / "empty.m4a"
            m4a_empty.write_bytes(ftyp + struct.pack(">I", 1) + b"moov" + b"\x00\x00")
            self.assertEqual(
                audio_metadata.read_audio_metadata(m4a_empty),
                audio_metadata.AudioMetadata(),
            )
            m4a_zero = tmp / "zero.m4a"
            m4a_zero.write_bytes(ftyp + struct.pack(">I", 0) + b"free" + b"\x00" * 8)
            self.assertEqual(
                audio_metadata.read_audio_metadata(m4a_zero),
                audio_metadata.AudioMetadata(),
            )

            # Large MP4 (>8 MiB simulated via stat) scans top-level atoms for moov.
            free_pad = _build_mp4_atom(b"free", b"\x00" * 16)
            large_data = ftyp + free_pad + _build_mp4_atom(b"moov", moov_body)
            m4a_big = tmp / "big.m4a"
            m4a_big.write_bytes(large_data)
            real_stat = pathlib.Path.stat
            import types as _types

            big_stat = _types.SimpleNamespace(st_mode=0o100644, st_size=9 * 1024 * 1024)
            with mock.patch.object(
                pathlib.Path,
                "stat",
                side_effect=lambda self, *a, **kw: (
                    big_stat if self == m4a_big else real_stat(self, *a, **kw)
                ),
                autospec=True,
            ):
                self.assertEqual(
                    audio_metadata.read_audio_metadata(m4a_big).artist, "Album A"
                )
            # Also verify large MP4 with size==0, size==1, truncated header, and OSError.
            big_edge = tmp / "big_edge.m4a"
            big_edge.write_bytes(
                ftyp
                + struct.pack(">I", 1)
                + b"free"
                + struct.pack(">Q", 20)
                + b"\x00" * 4
                + struct.pack(">I", 0)
                + b"mdat"
            )
            with mock.patch.object(
                pathlib.Path,
                "stat",
                side_effect=lambda self, *a, **kw: (
                    big_stat if self == big_edge else real_stat(self, *a, **kw)
                ),
                autospec=True,
            ):
                self.assertEqual(
                    audio_metadata.read_audio_metadata(big_edge),
                    audio_metadata.AudioMetadata(),
                )
            big_trunc = tmp / "big_trunc.m4a"
            big_trunc.write_bytes(ftyp + struct.pack(">I", 1) + b"free" + b"\x00\x00")
            with mock.patch.object(
                pathlib.Path,
                "stat",
                side_effect=lambda self, *a, **kw: (
                    big_stat if self == big_trunc else real_stat(self, *a, **kw)
                ),
                autospec=True,
            ):
                self.assertEqual(
                    audio_metadata.read_audio_metadata(big_trunc),
                    audio_metadata.AudioMetadata(),
                )
            # Large MP4 with short read + invalid size<8.
            big_bad = tmp / "big_bad.m4a"
            big_bad.write_bytes(ftyp + struct.pack(">I", 2) + b"free")
            with mock.patch.object(
                pathlib.Path,
                "stat",
                side_effect=lambda self, *a, **kw: (
                    big_stat if self == big_bad else real_stat(self, *a, **kw)
                ),
                autospec=True,
            ):
                self.assertEqual(
                    audio_metadata.read_audio_metadata(big_bad),
                    audio_metadata.AudioMetadata(),
                )

            # Truncated vorbis comment payloads & bad OGG / MP4 / WAV container edges.
            for bad_vc in (
                b"x",
                struct.pack("<I", 99) + b"v",
                b"\x00\x00\x00\x00" + struct.pack("<I", 1),
                b"\x00\x00\x00\x00"
                + struct.pack("<I", 1)
                + struct.pack("<I", 99)
                + b"a",
            ):
                bf = tmp / f"badvc_{len(bad_vc)}.flac"
                blk = bytes([0x80 | 4]) + len(bad_vc).to_bytes(3, "big") + bad_vc
                bf.write_bytes(b"fLaC" + blk)
                self.assertEqual(
                    audio_metadata.read_audio_metadata(bf),
                    audio_metadata.AudioMetadata(),
                )
            bad_m4a = tmp / "bad.m4a"
            bad_m4a.write_bytes(ftyp + struct.pack(">I", 4) + b"free")
            self.assertEqual(
                audio_metadata.read_audio_metadata(bad_m4a),
                audio_metadata.AudioMetadata(),
            )
            bad_wav = tmp / "bad.wav"
            bad_wav.write_bytes(
                b"RIFF\x00\x00\x00\x00WAVE"
                + b"LIST"
                + struct.pack("<I", 4)
                + b"XXXX"
                + b"ab"
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(bad_wav),
                audio_metadata.AudioMetadata(),
            )
            # Non-mp3 unknown magic falls through cleanly.
            unk = tmp / "unk.bin"
            unk.write_bytes(b"XXXX1234567890")
            self.assertEqual(
                audio_metadata.read_audio_metadata(unk),
                audio_metadata.AudioMetadata(),
            )

    def test_audio_metadata_remaining_defensive_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)

            # Unknown ID3 frame + WAV embedded non-ID3 `id3 ` chunk + unknown INFO subid + trailing odd byte.
            id3_unk = _build_id3v2_tag([("TXXX", b"\x00ignored")], version_major=3)
            mp3_unk = tmp / "unk_frame.mp3"
            mp3_unk.write_bytes(id3_unk)
            self.assertEqual(
                audio_metadata.read_audio_metadata(mp3_unk),
                audio_metadata.AudioMetadata(),
            )
            bad_id3_chunk = b"id3 " + struct.pack("<I", 10) + b"NOTID3DATA"
            wav_bad_id3 = tmp / "bad_id3.wav"
            wav_bad_id3.write_bytes(
                b"RIFF"
                + struct.pack("<I", 4 + len(bad_id3_chunk))
                + b"WAVE"
                + bad_id3_chunk
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(wav_bad_id3),
                audio_metadata.AudioMetadata(),
            )
            info_extra = b"INFO" + b"ICMT" + struct.pack("<I", 2) + b"hi"
            list_extra = b"LIST" + struct.pack("<I", len(info_extra)) + info_extra
            wav_extra = tmp / "extra.wav"
            wav_extra.write_bytes(
                b"RIFF"
                + struct.pack("<I", 4 + len(list_extra) + 4)
                + b"WAVE"
                + list_extra
                + b"JUNK"
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(wav_extra),
                audio_metadata.AudioMetadata(),
            )
            # WAV with ignored chunk type (neither LIST nor id3 ).
            wav_junk = tmp / "junk.wav"
            junk_blk = b"JUNK" + struct.pack("<I", 4) + b"\x00\x00\x00\x00"
            wav_junk.write_bytes(
                b"RIFF" + struct.pack("<I", 4 + len(junk_blk)) + b"WAVE" + junk_blk
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(wav_junk),
                audio_metadata.AudioMetadata(),
            )

            # FLAC: vendor fills payload (no room for comment count), invalid base64 picture,
            # duplicate tag key, non-front second picture, and header loop cap.
            vc_dup = _build_vorbis_comment_payload(
                [
                    "TITLE=First",
                    "TITLE=Second",
                    "METADATA_BLOCK_PICTURE=!!!notbase64!!!",
                    "METADATA_BLOCK_PICTURE="
                    + base64.b64encode(b"too_short").decode("ascii"),
                ]
            )
            vc_short_cnt = struct.pack("<I", 6) + b"abcdef"
            pic_back = _build_flac_picture_payload(
                _FAKE_JPEG, mime="image/jpeg", pic_type=4
            )
            pic_front = _build_flac_picture_payload(
                _FAKE_PNG, mime="image/png", pic_type=3
            )
            flac_more = tmp / "more.flac"
            flac_more.write_bytes(
                b"fLaC"
                + bytes([4])
                + len(vc_short_cnt).to_bytes(3, "big")
                + vc_short_cnt
                + bytes([4])
                + len(vc_dup).to_bytes(3, "big")
                + vc_dup
                + bytes([6])
                + len(pic_back).to_bytes(3, "big")
                + pic_back
                + bytes([6])
                + len(pic_front).to_bytes(3, "big")
                + pic_front
                + bytes([6])
                + len(pic_back).to_bytes(3, "big")
                + pic_back
            )
            m_more = audio_metadata.read_audio_metadata(flac_more)
            self.assertEqual(m_more.title, "First")
            self.assertEqual(m_more.cover_art_ext, ".png")

            # OGG: second page lacks OggS magic + multi-segment 255-byte packet.
            long_pkt = b"\x03vorbis" + _build_vorbis_comment_payload(
                ["TITLE=" + "A" * 260]
            )
            ogg_long = tmp / "long.ogg"
            ogg_long.write_bytes(
                _build_ogg_page(b"\x01vorbis" + b"\x00" * 10, page_seq=0)
                + _build_ogg_page(long_pkt, page_seq=1)
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(ogg_long).title, "A" * 260
            )
            ogg_bad2 = tmp / "bad2.ogg"
            ogg_bad2.write_bytes(
                _build_ogg_page(b"\x01x", page_seq=0) + b"NOOG" + b"\x00" * 30
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(ogg_bad2),
                audio_metadata.AudioMetadata(),
            )

            # MP4: moov/meta without ilst + duplicate covr keeps first valid image.
            def data_atom(payload: bytes) -> bytes:
                return _build_mp4_atom(
                    b"data", b"\x00\x00\x00\x01\x00\x00\x00\x00" + payload
                )

            ilst_covr2 = _build_mp4_atom(
                b"ilst",
                _build_mp4_atom(b"covr", data_atom(_FAKE_PNG))
                + _build_mp4_atom(b"covr", data_atom(_FAKE_JPEG)),
            )
            ftyp = _build_mp4_atom(b"ftyp", b"M4A \x00\x00\x00\x00M4A ")
            m4a_covr2 = tmp / "covr2.m4a"
            m4a_covr2.write_bytes(
                ftyp
                + _build_mp4_atom(
                    b"moov", _build_mp4_atom(b"udta", _build_mp4_atom(b"free", b""))
                )
                + _build_mp4_atom(
                    b"moov",
                    _build_mp4_atom(
                        b"meta", b"\x00\x00\x00\x00" + _build_mp4_atom(b"free", b"")
                    ),
                )
                + _build_mp4_atom(
                    b"moov",
                    _build_mp4_atom(b"meta", b"\x00\x00\x00\x00" + ilst_covr2),
                )
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(m4a_covr2).cover_art_ext, ".png"
            )

            # Large MP4 where header read is truncated right after ftyp.
            import types as _types

            m4a_short_big = tmp / "short_big.m4a"
            m4a_short_big.write_bytes(ftyp + b"x")
            real_stat = pathlib.Path.stat
            big_stat = _types.SimpleNamespace(st_mode=0o100644, st_size=9 * 1024 * 1024)
            with mock.patch.object(
                pathlib.Path,
                "stat",
                side_effect=lambda self, *a, **kw: (
                    big_stat if self == m4a_short_big else real_stat(self, *a, **kw)
                ),
                autospec=True,
            ):
                self.assertEqual(
                    audio_metadata.read_audio_metadata(m4a_short_big),
                    audio_metadata.AudioMetadata(),
                )

            # FLAC hitting _MAX_TAG_READ_BYTES cap exits cleanly.
            flac_cap = tmp / "cap.flac"
            big_skip = bytes([1]) + (8 * 1024 * 1024).to_bytes(3, "big")
            flac_cap.write_bytes(b"fLaC" + big_skip)
            self.assertEqual(
                audio_metadata.read_audio_metadata(flac_cap),
                audio_metadata.AudioMetadata(),
            )

            # WAV whose stat().st_size exceeds actual file length hits truncated chunk_hdr break.
            wav_trunc = tmp / "trunc.wav"
            wav_trunc.write_bytes(b"RIFF\x04\x00\x00\x00WAVE")
            trunc_stat = _types.SimpleNamespace(st_mode=0o100644, st_size=64)
            with mock.patch.object(
                pathlib.Path,
                "stat",
                side_effect=lambda self, *a, **kw: (
                    trunc_stat if self == wav_trunc else real_stat(self, *a, **kw)
                ),
                autospec=True,
            ):
                self.assertEqual(
                    audio_metadata.read_audio_metadata(wav_trunc),
                    audio_metadata.AudioMetadata(),
                )

            # MP3 where stat() raises OSError inside _read_id3v1 (Py3.12-3.14 safe).
            mp3_stat_err = tmp / "stat_err.mp3"
            mp3_stat_err.write_bytes(b"\xff\xfb\x90\x00" + b"\x00" * 16)

            def _fail_id3v1_stat(
                self: pathlib.Path, *a: object, **kw: object
            ) -> object:
                if self == mp3_stat_err:
                    frame = sys._getframe(1)
                    while frame is not None:
                        if frame.f_code.co_name == "_read_id3v1":
                            raise OSError("stat failed")
                        frame = frame.f_back
                return real_stat(self, *a, **kw)

            with mock.patch.object(
                pathlib.Path, "stat", side_effect=_fail_id3v1_stat, autospec=True
            ):
                self.assertEqual(
                    audio_metadata.read_audio_metadata(mp3_stat_err),
                    audio_metadata.AudioMetadata(),
                )

            # Second open() raising OSError exercises per-format OSError fallback handlers.
            real_open = pathlib.Path.open
            for path, payload in (
                (tmp / "err.mp3", id3_unk),
                (tmp / "err.flac", flac_more.read_bytes()),
                (tmp / "err.ogg", ogg_long.read_bytes()),
                (tmp / "err.m4a", m4a_covr2.read_bytes()),
                (tmp / "err.wav", wav_junk.read_bytes()),
            ):
                path.write_bytes(payload)
                calls = {"n": 0}

                def _fail_second_open(
                    self: pathlib.Path,
                    *args: object,
                    _c: dict[str, int] = calls,
                    _p: pathlib.Path = path,
                    **kwargs: object,
                ):
                    if self == _p:
                        _c["n"] += 1
                        if _c["n"] >= 2:
                            raise OSError("disk read error")
                    return real_open(self, *args, **kwargs)  # type: ignore[arg-type]

                with mock.patch.object(
                    pathlib.Path, "open", side_effect=_fail_second_open, autospec=True
                ):
                    self.assertEqual(
                        audio_metadata.read_audio_metadata(path),
                        audio_metadata.AudioMetadata(),
                    )

            # WAV with embedded id3  chunk + truncated chunk header.
            id3_chunk_data = _build_id3v2_tag(
                [("TIT2", b"\x03WavId3")], version_major=3
            )
            id3_chunk = (
                b"id3 " + struct.pack("<I", len(id3_chunk_data)) + id3_chunk_data
            )
            if len(id3_chunk_data) % 2:
                id3_chunk += b"\x00"
            wav_id3 = tmp / "id3.wav"
            wav_id3.write_bytes(
                b"RIFF" + struct.pack("<I", 4 + len(id3_chunk)) + b"WAVE" + id3_chunk
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(wav_id3).title, "WavId3"
            )


def _build_vorbis_comment_block_with_edges(comments: list[str]) -> bytes:
    return _build_vorbis_comment_payload(comments)


if __name__ == "__main__":
    unittest.main()
