from __future__ import annotations

import base64
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

from stepcovnet.core import audio_metadata
from tests.core import _audio_metadata_test_helpers as _h


class AudioMetadataContainerEdgesTest(unittest.TestCase):
    def test_flac_ogg_mp4_and_wav_edge_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)

            # FLAC with skipped block, bad picture payloads, malformed vorbis comments,
            # and vorbis-comment embedded art.
            vc_b64 = base64.b64encode(
                _h._build_flac_picture_payload(
                    _h._FAKE_JPEG, mime="image/jpeg", pic_type=3
                )
            ).decode("ascii")
            vc_raw = _h._build_vorbis_comment_block_with_edges(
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
            zero_img_pic = _h._build_flac_picture_payload(
                b"", mime="image/png", pic_type=3
            )
            zero_img_blk = (
                bytes([6]) + len(zero_img_pic).to_bytes(3, "big") + zero_img_pic
            )
            unknown_ext_pic = _h._build_flac_picture_payload(
                b"xxxx", mime="image/bmp", pic_type=3
            )
            unknown_ext_blk = (
                bytes([6]) + len(unknown_ext_pic).to_bytes(3, "big") + unknown_ext_pic
            )
            good_pic = _h._build_flac_picture_payload(
                _h._FAKE_PNG, mime="image/png", pic_type=3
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
            opus_pkt = b"OpusTags" + _h._build_vorbis_comment_payload(
                ["TITLE=Opus Song"]
            )
            ogg_opus = tmp / "song.opus"
            ogg_opus.write_bytes(
                _h._build_ogg_page(b"OpusHead" + b"\x00" * 10, page_seq=0)
                + _h._build_ogg_page(opus_pkt, page_seq=1)
                + _h._build_ogg_page(b"extra", page_seq=2)
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(ogg_opus).title, "Opus Song"
            )

            for name, content in (
                ("bad_magic.ogg", b"OggS" + b"\x00" * 30 + b"NOTO"),
                ("trunc_seg.ogg", b"OggS" + b"\x00" * 22 + bytes([20])),
                ("trunc_body.ogg", b"OggS" + b"\x00" * 22 + bytes([1, 200]) + b"x"),
                ("no_comment.ogg", _h._build_ogg_page(b"\x01other", page_seq=0)),
            ):
                p = tmp / name
                p.write_bytes(content)
                self.assertEqual(
                    audio_metadata.read_audio_metadata(p),
                    audio_metadata.AudioMetadata(),
                )

            # MP4 with aART, non-data subatom, size==0 atom, extended size==1 atom,
            # and large-file scan.
            def data_atom(payload: bytes) -> bytes:
                return _h._build_mp4_atom(
                    b"data", b"\x00\x00\x00\x01\x00\x00\x00\x00" + payload
                )

            ilst_body = (
                _h._build_mp4_atom(
                    b"aART", _h._build_mp4_atom(b"skip", b"123") + data_atom(b"Album A")
                )
                + _h._build_mp4_atom(b"covr", data_atom(b"notimg"))
                + _h._build_mp4_atom(b"free", b"")
            )
            meta_atom = _h._build_mp4_atom(
                b"meta", b"\x00\x00\x00\x00" + _h._build_mp4_atom(b"ilst", ilst_body)
            )
            moov_body = _h._build_mp4_atom(b"udta", meta_atom)
            moov_ext = (
                struct.pack(">I", 1)
                + b"moov"
                + struct.pack(">Q", 16 + len(moov_body))
                + moov_body
            )
            ftyp = _h._build_mp4_atom(b"ftyp", b"M4A \x00\x00\x00\x00M4A ")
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
            free_pad = _h._build_mp4_atom(b"free", b"\x00" * 16)
            large_data = ftyp + free_pad + _h._build_mp4_atom(b"moov", moov_body)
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
            # Also verify large MP4 with size==0, size==1, truncated header,
            # and OSError.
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

            # Unknown ID3 frame, WAV non-ID3 `id3 ` chunk, unknown INFO subid,
            # and trailing odd byte.
            id3_unk = _h._build_id3v2_tag([("TXXX", b"\x00ignored")], version_major=3)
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

            # FLAC: vendor fills payload (no room for comment count), invalid
            # base64 picture,
            # duplicate tag key, non-front second picture, and header loop cap.
            vc_dup = _h._build_vorbis_comment_payload(
                [
                    "TITLE=First",
                    "TITLE=Second",
                    "METADATA_BLOCK_PICTURE=!!!notbase64!!!",
                    "METADATA_BLOCK_PICTURE="
                    + base64.b64encode(b"too_short").decode("ascii"),
                ]
            )
            vc_short_cnt = struct.pack("<I", 6) + b"abcdef"
            pic_back = _h._build_flac_picture_payload(
                _h._FAKE_JPEG, mime="image/jpeg", pic_type=4
            )
            pic_front = _h._build_flac_picture_payload(
                _h._FAKE_PNG, mime="image/png", pic_type=3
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
            long_pkt = b"\x03vorbis" + _h._build_vorbis_comment_payload(
                ["TITLE=" + "A" * 260]
            )
            ogg_long = tmp / "long.ogg"
            ogg_long.write_bytes(
                _h._build_ogg_page(b"\x01vorbis" + b"\x00" * 10, page_seq=0)
                + _h._build_ogg_page(long_pkt, page_seq=1)
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(ogg_long).title, "A" * 260
            )
            ogg_bad2 = tmp / "bad2.ogg"
            ogg_bad2.write_bytes(
                _h._build_ogg_page(b"\x01x", page_seq=0) + b"NOOG" + b"\x00" * 30
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(ogg_bad2),
                audio_metadata.AudioMetadata(),
            )

            # MP4: moov/meta without ilst + duplicate covr keeps first valid image.
            def data_atom(payload: bytes) -> bytes:
                return _h._build_mp4_atom(
                    b"data", b"\x00\x00\x00\x01\x00\x00\x00\x00" + payload
                )

            ilst_covr2 = _h._build_mp4_atom(
                b"ilst",
                _h._build_mp4_atom(b"covr", data_atom(_h._FAKE_PNG))
                + _h._build_mp4_atom(b"covr", data_atom(_h._FAKE_JPEG)),
            )
            ftyp = _h._build_mp4_atom(b"ftyp", b"M4A \x00\x00\x00\x00M4A ")
            m4a_covr2 = tmp / "covr2.m4a"
            m4a_covr2.write_bytes(
                ftyp
                + _h._build_mp4_atom(
                    b"moov",
                    _h._build_mp4_atom(b"udta", _h._build_mp4_atom(b"free", b"")),
                )
                + _h._build_mp4_atom(
                    b"moov",
                    _h._build_mp4_atom(
                        b"meta", b"\x00\x00\x00\x00" + _h._build_mp4_atom(b"free", b"")
                    ),
                )
                + _h._build_mp4_atom(
                    b"moov",
                    _h._build_mp4_atom(b"meta", b"\x00\x00\x00\x00" + ilst_covr2),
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

            # WAV whose stat().st_size exceeds file length hits truncated
            # chunk_hdr break.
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

            # MP3 where stat() raises OSError inside read_id3v1 (Py3.12-3.14 safe).
            mp3_stat_err = tmp / "stat_err.mp3"
            mp3_stat_err.write_bytes(b"\xff\xfb\x90\x00" + b"\x00" * 16)

            def _fail_id3v1_stat(
                self: pathlib.Path, *a: object, **kw: object
            ) -> object:
                if self == mp3_stat_err:
                    frame = sys._getframe(1)
                    while frame is not None:
                        if frame.f_code.co_name == "read_id3v1":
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

            # Second open() raising OSError exercises per-format OSError fallback
            # handlers.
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
            id3_chunk_data = _h._build_id3v2_tag(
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

            # Truncated FLAC block payload (valid Vorbis comment whose block header
            # claims 10 extra bytes): removing `if len(payload) < length: break`
            # would parse TITLE=Trunc and fail.
            vc_trunc = _h._build_vorbis_comment_payload(["TITLE=Trunc"])
            flac_trunc_blk = tmp / "trunc_blk.flac"
            flac_trunc_blk.write_bytes(
                b"fLaC"
                + bytes([0x80 | 4])
                + (len(vc_trunc) + 10).to_bytes(3, "big")
                + vc_trunc
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(flac_trunc_blk),
                audio_metadata.AudioMetadata(),
            )
            # Cumulative budget: 100B padding advances bytes_read to 108, then a real
            # full-length type-4 block of (_MAX_TAG_READ_BYTES - 28) bytes exceeds
            # remaining budget while staying <= _MAX_TAG_READ_BYTES individually.
            flac_cum = tmp / "cum_cap.flac"
            pad_100 = bytes([1]) + (100).to_bytes(3, "big") + b"\x00" * 100
            vc_inner = _h._build_vorbis_comment_payload(["TITLE=ShouldSkip"])
            over_rem_len = audio_metadata._MAX_TAG_READ_BYTES - 28
            vc_padded = vc_inner + b"\x00" * (over_rem_len - len(vc_inner))
            vc_over = bytes([0x80 | 4]) + over_rem_len.to_bytes(3, "big") + vc_padded
            flac_cum.write_bytes(b"fLaC" + pad_100 + vc_over)
            self.assertEqual(
                audio_metadata.read_audio_metadata(flac_cum),
                audio_metadata.AudioMetadata(),
            )

            # Large MP4 with 64-bit extended non-moov atom whose size=12 < 16 header:
            # bytes 12..24 decode as a valid 12-byte `free` atom leading into `valid_moov`,
            # so old `size < 8` code would parse cover_art_ext=".png"; fixed `size < 16` breaks.
            big_bad64 = tmp / "big_bad64.m4a"
            bad64_and_trap = (
                struct.pack(">I", 1)
                + b"free"
                + struct.pack(">Q", 12)
                + b"free\x00\x00\x00\x00"
            )
            valid_moov = _h._build_mp4_atom(
                b"moov",
                _h._build_mp4_atom(b"meta", b"\x00\x00\x00\x00" + ilst_covr2),
            )
            big_bad64.write_bytes(ftyp + bad64_and_trap + valid_moov)
            with mock.patch.object(
                pathlib.Path,
                "stat",
                side_effect=lambda self, *a, **kw: (
                    big_stat if self == big_bad64 else real_stat(self, *a, **kw)
                ),
                autospec=True,
            ):
                self.assertEqual(
                    audio_metadata.read_audio_metadata(big_bad64),
                    audio_metadata.AudioMetadata(),
                )

            # Truncated WAV LIST/INFO subchunk stops cleanly instead of reading garbage.
            trunc_info = b"INFO" + b"INAM" + struct.pack("<I", 99) + b"ab"
            trunc_list = b"LIST" + struct.pack("<I", len(trunc_info)) + trunc_info
            wav_trunc_sub = tmp / "trunc_sub.wav"
            wav_trunc_sub.write_bytes(
                b"RIFF" + struct.pack("<I", 4 + len(trunc_list)) + b"WAVE" + trunc_list
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(wav_trunc_sub),
                audio_metadata.AudioMetadata(),
            )

            # Symlink loop, ENAMETOOLONG, and Python 3.12-3.14 is_file() OSError return empty.
            loop_a = tmp / "loop_a.mp3"
            loop_b = tmp / "loop_b.mp3"
            loop_a.symlink_to(loop_b)
            loop_b.symlink_to(loop_a)
            self.assertEqual(
                audio_metadata.read_audio_metadata(loop_a),
                audio_metadata.AudioMetadata(),
            )
            self.assertEqual(
                audio_metadata.read_audio_metadata(tmp / ("a" * 300 + ".mp3")),
                audio_metadata.AudioMetadata(),
            )
            with mock.patch.object(
                pathlib.Path,
                "is_file",
                side_effect=OSError("permission denied"),
                autospec=True,
            ):
                self.assertEqual(
                    audio_metadata.read_audio_metadata(wav_id3),
                    audio_metadata.AudioMetadata(),
                )


if __name__ == "__main__":
    unittest.main()
