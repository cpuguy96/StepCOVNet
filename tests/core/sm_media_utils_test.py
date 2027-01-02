import pathlib
import tempfile
import unittest.mock

import pytest

from stepcovnet.core import sm_media_utils


def test_extract_sm_header_strips_bom_and_notes() -> None:
    raw = "\ufeff#TITLE:Demo;\n#ARTIST:Tester;\n#NOTES:\n     dance-single:\n"
    assert sm_media_utils.extract_sm_header(raw) == "#TITLE:Demo;\n#ARTIST:Tester;\n"
    assert sm_media_utils.extract_sm_header("#TITLE:NoNotes;") == "#TITLE:NoNotes;"


def test_extract_sm_tag_case_insensitive_and_bom() -> None:
    raw = "\ufeff#title:  My Song  ;\n#ARTIST:Someone;\n"
    assert sm_media_utils.extract_sm_tag(raw, "TITLE") == "My Song"
    assert sm_media_utils.extract_sm_tag(raw, "TITLE") == "My Song"  # cached regex
    assert sm_media_utils.extract_sm_tag(raw, "SUBTITLE") == ""


def test_iter_bgchange_entries_strips_comments_and_skips_invalid() -> None:
    raw = (
        "0.000=bg.avi=1.000=1=0=1 // intro\n,"
        "bad_beat=skip.avi=1.0,\n"
        "nan=nan.avi=1.0,\n"
        "inf=inf.avi=1.0,\n"
        "no_equals_entry,\n"
        "16.5=end.png=1.0=0=0=0\n"
    )
    entries = list(sm_media_utils.iter_bgchange_entries(raw))
    assert entries == [
        (0.0, ["0.000", "bg.avi", "1.000", "1", "0", "1"]),
        (16.5, ["16.5", "end.png", "1.0", "0", "0", "0"]),
    ]


def test_resolve_local_file_exact_case_insensitive_and_guards() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        pack = root / "song"
        sub = pack / "SubDir"
        sub.mkdir(parents=True)
        exact = pack / "Banner.PNG"
        exact.write_bytes(b"png")
        nested = sub / "Video.AVI"
        nested.write_bytes(b"avi")
        outside = root / "secret.txt"
        outside.write_text("nope", encoding="utf-8")
        escape_link = pack / "escape.txt"
        escape_link.symlink_to(outside)

        assert sm_media_utils.resolve_local_file(pack, "Banner.PNG") == exact
        assert sm_media_utils.resolve_local_file(pack, "banner.png") == exact
        assert sm_media_utils.resolve_local_file(pack, r"subdir\video.avi") == nested
        assert sm_media_utils.resolve_local_file(pack, "missing.png") is None
        assert sm_media_utils.resolve_local_file(pack, "") is None
        assert sm_media_utils.resolve_local_file(pack, ".") is None
        assert sm_media_utils.resolve_local_file(pack, "bad\x00name.png") is None
        assert sm_media_utils.resolve_local_file(pack, "/etc/passwd") is None
        assert sm_media_utils.resolve_local_file(pack, r"C:\Windows\win.ini") is None
        assert sm_media_utils.resolve_local_file(pack, "../secret.txt") is None
        assert sm_media_utils.resolve_local_file(pack, "escape.txt") is None
        assert sm_media_utils.resolve_local_file(pack, "SubDir") is None
        loop_a = pack / "loop_a.png"
        loop_b = pack / "loop_b.png"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        assert sm_media_utils.resolve_local_file(pack, "loop_a.png") is None
        with unittest.mock.patch.object(
            pathlib.Path,
            "resolve",
            side_effect=RuntimeError("Symlink loop"),
            autospec=True,
        ):
            assert sm_media_utils.resolve_local_file(pack, "Banner.PNG") is None


@pytest.mark.parametrize(
    ("title", "artist", "expected"),
    [
        ("Hatsune Miku - World is Mine", "Hatsune Miku", "World is Mine"),
        ("hatsune miku – World is Mine", "Hatsune Miku", "World is Mine"),
        ("Hatsune Miku — Love Is War", "Hatsune Miku", "Love Is War"),
        ("Sub-Zero", "Sub", "Sub-Zero"),
        ("World is Mine", "Hatsune Miku", "World is Mine"),
        ("World is Mine", "", "World is Mine"),
        ("", "Hatsune Miku", ""),
        # Multi-artist credits: full match takes priority, else primary leading artist.
        (
            "Hatsune Miku - Triple Baka(feat. Akita Neru & Kasane Teto)",
            "Hatsune Miku, Akita Neru & Kasane Teto",
            "Triple Baka(feat. Akita Neru & Kasane Teto)",
        ),
        (
            "Hatsune Miku & Kagamine Rin - Kichin To Chicken",
            "Hatsune Miku & Kagamine Rin",
            "Kichin To Chicken",
        ),
        ("Hatsune Miku - Duet", "Hatsune Miku & Kagamine Rin", "Duet"),
        ("Hatsune Miku - Track", "Hatsune Miku; Akita Neru", "Track"),
        ("Artist A - Track", "Artist A / Artist B", "Track"),
        ("Artist A - Track", "Artist A \u00d7 Artist B", "Track"),
        ("Kagamine Rin - Song", "Kagamine Rin feat. Len", "Song"),
        ("Kagamine Rin - Song", "Kagamine Rin ft. Len", "Song"),
        ("DJ A - Remix", "DJ A vs. DJ B", "Remix"),
        ("DJ A - Track", "DJ A (feat. B)", "Track"),
        ("初音ミク - 千本桜", "初音ミク, 鏡音リン", "千本桜"),
        ("Artist - ", "Artist, Guest", "Artist -"),
        ("Triple Baka", ", Solo", "Triple Baka"),
        # Single-artist / band names with internal punctuation or 'with' are NOT split.
        ("AC - Highway", "AC/DC", "AC - Highway"),
        ("K - Pop/Stars", "K/DA", "K - Pop/Stars"),
        ("Steins - Hacking", "Steins;Gate", "Steins - Hacking"),
        ("Dance- - Night", "Dance-With-Me", "Dance- - Night"),
        ("A- - Song", "A-feat-B", "A- - Song"),
        ("A- - Song", "A-vs-B", "A- - Song"),
        ("A. - Song", "A.with.B", "A. - Song"),
        ("Dance - Riot", "Dance with the Dead", "Dance - Riot"),
    ],
)
def test_strip_redundant_artist_prefix(title: str, artist: str, expected: str) -> None:
    assert sm_media_utils.strip_redundant_artist_prefix(title, artist) == expected


def test_sanitize_sm_tag_and_song_folder_name() -> None:
    assert sm_media_utils.sanitize_sm_tag("  Hello;\r\nWorld  ") == "Hello,  World"
    assert (
        sm_media_utils.sanitize_song_folder_name("  Song: A/B*C?  .") == "Song_ A_B_C_"
    )
    assert sm_media_utils.sanitize_song_folder_name("   ...  ") == "stepcovnet_song"
    assert sm_media_utils.sanitize_song_folder_name("", fallback="custom") == "custom"
