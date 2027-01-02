from __future__ import annotations

import pathlib
import struct
import tempfile
import unittest
from unittest import mock

from stepcovnet.core import audio_metadata, audio_metadata_id3


def _encode_syncsafe(val: int) -> bytes:
    return bytes(
        [
            (val >> 21) & 0x7F,
            (val >> 14) & 0x7F,
            (val >> 7) & 0x7F,
            val & 0x7F,
        ]
    )


def _id3v22_frame(frame_id: bytes, payload: bytes) -> bytes:
    return frame_id + len(payload).to_bytes(3, "big") + payload


def _id3v23_frame(frame_id: bytes, payload: bytes, flags: int = 0) -> bytes:
    return frame_id + struct.pack(">IH", len(payload), flags) + payload


def _id3v24_frame(frame_id: bytes, payload: bytes, flags: int = 0) -> bytes:
    return (
        frame_id + _encode_syncsafe(len(payload)) + struct.pack(">H", flags) + payload
    )


class AudioMetadataId3Test(unittest.TestCase):
    def test_facade_identity_and_text_genre_image_helpers(self) -> None:
        self.assertIs(audio_metadata.AudioMetadata, audio_metadata_id3.AudioMetadata)
        self.assertIs(
            audio_metadata.detect_image_extension,
            audio_metadata_id3.detect_image_extension,
        )
        self.assertEqual(
            audio_metadata_id3.clean_text("  Hi\x00\r\n  World "), "Hi World"
        )
        self.assertEqual(audio_metadata_id3.clean_genre("(17)"), "Rock")
        self.assertEqual(audio_metadata_id3.clean_genre("(17)Synthwave"), "Synthwave")
        self.assertEqual(audio_metadata_id3.clean_genre("(999)"), "")
        self.assertEqual(audio_metadata_id3.clean_genre("52"), "Electronic")
        self.assertEqual(audio_metadata_id3.clean_genre("999"), "999")
        self.assertEqual(audio_metadata_id3.clean_genre("Drum & Bass"), "Drum & Bass")
        self.assertEqual(audio_metadata_id3.clean_genre("   "), "")
        self.assertEqual(
            audio_metadata_id3.decode_syncsafe_u32(_encode_syncsafe(300)), 300
        )

        # Magic bytes + all MIME fallbacks + short/unknown payloads
        self.assertEqual(
            audio_metadata_id3.detect_image_extension(b"\xff\xd8\xff\xe0"), ".jpg"
        )
        self.assertEqual(
            audio_metadata_id3.detect_image_extension(b"\x89PNG\r\n\x1a\n"), ".png"
        )
        self.assertEqual(
            audio_metadata_id3.detect_image_extension(b"RIFF1234WEBP"), ".webp"
        )
        self.assertEqual(audio_metadata_id3.detect_image_extension(b"GIF89a"), ".gif")
        self.assertEqual(
            audio_metadata_id3.detect_image_extension(b"0000", "image/jpeg"), ".jpg"
        )
        self.assertEqual(
            audio_metadata_id3.detect_image_extension(b"0000", "image/png"), ".png"
        )
        self.assertEqual(
            audio_metadata_id3.detect_image_extension(b"0000", "image/webp"), ".webp"
        )
        self.assertEqual(
            audio_metadata_id3.detect_image_extension(b"0000", "image/gif"), ".gif"
        )
        self.assertEqual(
            audio_metadata_id3.detect_image_extension(b"0000", "application/pdf"), ""
        )
        self.assertEqual(audio_metadata_id3.detect_image_extension(b"abc"), "")

    def test_parse_id3v2_versions_encodings_headers_unsync_and_apic(self) -> None:
        # Invalid / unsupported headers return empty metadata cleanly.
        self.assertEqual(
            audio_metadata_id3.parse_id3v2_bytes(b"NOPE"),
            audio_metadata_id3.AudioMetadata(),
        )
        self.assertEqual(
            audio_metadata_id3.parse_id3v2_bytes(b"ID3\x05\x00\x00\x00\x00\x00\x00"),
            audio_metadata_id3.AudioMetadata(),
        )

        # ID3v2.2 with 3-byte frames, TP2 fallback, PIC frame, and NUL padding stop.
        jpg = b"\xff\xd8\xff\xe0" + b"\x01" * 8
        pic_payload = b"\x00JPG\x03front\x00" + jpg
        body_v22 = (
            _id3v22_frame(b"TT2", b"\x00V22 Title")
            + _id3v22_frame(b"TT3", b"\x00Edit")
            + _id3v22_frame(b"TP2", b"\x00Album Artist")
            + _id3v22_frame(b"TCO", b"\x00(52)")
            + _id3v22_frame(b"PIC", pic_payload)
            + b"\x00\x00\x00"
        )
        tag_v22 = b"ID3\x02\x00\x00" + _encode_syncsafe(len(body_v22)) + body_v22
        m22 = audio_metadata_id3.parse_id3v2_bytes(tag_v22)
        self.assertEqual(m22.title, "V22 Title")
        self.assertEqual(m22.subtitle, "Edit")
        self.assertEqual(m22.artist, "Album Artist")
        self.assertEqual(m22.genre, "Electronic")
        self.assertEqual(m22.cover_art_bytes, jpg)
        self.assertEqual(m22.cover_art_ext, ".jpg")

        # ID3v2.3 with tag-level unsync (0x80), extended header (0x40), UTF-16 BOM,
        # UTF-16-BE, unknown encoding, malformed APICs, and front-over-back APIC priority.
        png = b"\x89PNG\r\n\x1a\n" + b"\x02" * 8
        back_apic = (
            b"\x01image/jpeg\x00\x04" + "back".encode("utf-16") + b"\x00\x00" + jpg
        )
        front_apic = (
            b"\x02image/png\x00\x03" + "front".encode("utf-16-be") + b"\x00\x00" + png
        )
        bad_apic_short = b"\x00ab"
        bad_apic_no_nul = b"\x00image/png"
        bad_apic_unrecognized = b"\x00\x00\x03desc\x00not_an_image"
        ext_hdr_v23 = struct.pack(">I", 6) + b"\x00" * 6
        raw_v23_frames = (
            _id3v23_frame(b"TIT2", b"\x01" + "UTF16 Title".encode("utf-16"))
            + _id3v23_frame(b"TIT3", b"\x02" + "BE Sub".encode("utf-16-be"))
            + _id3v23_frame(b"TPE2", b"\x09Fallback UTF8")
            + _id3v23_frame(b"APIC", bad_apic_short)
            + _id3v23_frame(b"APIC", bad_apic_no_nul)
            + _id3v23_frame(b"APIC", bad_apic_unrecognized)
            + _id3v23_frame(b"APIC", back_apic)
            + _id3v23_frame(b"APIC", front_apic)
        )
        body_v23 = (ext_hdr_v23 + raw_v23_frames).replace(b"\xff", b"\xff\x00")
        tag_v23 = (
            b"ID3\x03\x00" + bytes([0xC0]) + _encode_syncsafe(len(body_v23)) + body_v23
        )
        m23 = audio_metadata_id3.parse_id3v2_bytes(tag_v23)
        self.assertEqual(m23.title, "UTF16 Title")
        self.assertEqual(m23.subtitle, "BE Sub")
        self.assertEqual(m23.artist, "Fallback UTF8")
        self.assertEqual(m23.cover_art_bytes, png)
        self.assertEqual(m23.cover_art_ext, ".png")

        # ID3v2.4 with syncsafe extended header, per-frame unsync (0x0002), and DLI (0x0001).
        ext_hdr_v24 = _encode_syncsafe(6) + b"\x01\x00"
        dli_unsync_payload = struct.pack(">I", 6) + (b"\x03" + b"V24\xff\x00!").replace(
            b"\xff\x00", b"\xff\x00"
        )
        body_v24 = ext_hdr_v24 + _id3v24_frame(
            b"TIT2", dli_unsync_payload, flags=0x0003
        )
        tag_v24 = (
            b"ID3\x04\x00" + bytes([0x40]) + _encode_syncsafe(len(body_v24)) + body_v24
        )
        m24 = audio_metadata_id3.parse_id3v2_bytes(tag_v24)
        self.assertTrue(m24.title.startswith("V24"))

    def test_read_id3v1_direct_and_defensive_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self.assertEqual(
                audio_metadata_id3.read_id3v1(root / "missing.mp3"),
                audio_metadata_id3.AudioMetadata(),
            )
            short = root / "short.mp3"
            short.write_bytes(b"short")
            self.assertEqual(
                audio_metadata_id3.read_id3v1(short),
                audio_metadata_id3.AudioMetadata(),
            )

            # >=128-byte file without TAG trailer returns empty metadata
            no_tag = root / "notag.mp3"
            no_tag.write_bytes(b"\x00" * 200)
            self.assertEqual(
                audio_metadata_id3.read_id3v1(no_tag),
                audio_metadata_id3.AudioMetadata(),
            )

            # Valid ID3v1 with known genre index
            v1_path = root / "v1.mp3"
            trailer = (
                b"TAG"
                + b"Legacy Song".ljust(30, b"\x00")
                + b"Legacy Artist".ljust(30, b"\x00")
                + b"Album".ljust(30, b"\x00")
                + b"1999"
                + b"Comment".ljust(30, b"\x00")
                + bytes([17])
            )
            v1_path.write_bytes(b"\x00" * 64 + trailer)
            v1_meta = audio_metadata_id3.read_id3v1(v1_path)
            self.assertEqual(v1_meta.title, "Legacy Song")
            self.assertEqual(v1_meta.artist, "Legacy Artist")
            self.assertEqual(v1_meta.genre, "Rock")

            # Genre index >= 80 maps to empty string cleanly
            v1_unk_genre = root / "v1_unk_genre.mp3"
            v1_unk_genre.write_bytes(b"\x00" * 64 + trailer[:-1] + bytes([255]))
            self.assertEqual(audio_metadata_id3.read_id3v1(v1_unk_genre).genre, "")

            # OSError during stat() returns empty metadata cleanly
            with mock.patch.object(
                pathlib.Path, "stat", side_effect=OSError("stat boom"), autospec=True
            ):
                self.assertEqual(
                    audio_metadata_id3.read_id3v1(v1_path),
                    audio_metadata_id3.AudioMetadata(),
                )


if __name__ == "__main__":
    unittest.main()
