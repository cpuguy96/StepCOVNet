from __future__ import annotations

import struct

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


def _build_vorbis_comment_block_with_edges(comments: list[str]) -> bytes:
    return _build_vorbis_comment_payload(comments)
