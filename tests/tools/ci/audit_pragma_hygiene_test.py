from __future__ import annotations

import pathlib
import tempfile

from tools.ci import audit_pragma_hygiene

_NOCOVER = "# " + "pragma: no cover"


def _write(root: pathlib.Path, rel: str, content: str) -> pathlib.Path:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def test_scan_file_ignores_strings_and_detects_comments_and_headers() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        clean = _write(root, "src/clean.py", 'x = 1\ny = "hello world"\n')
        assert audit_pragma_hygiene.scan_file(clean, "src/clean.py") == []

        mixed = _write(
            root,
            "src/mixed.py",
            "\n".join(
                [
                    f'DOC = "{_NOCOVER} inside string"',
                    "# regular comment about pragma",
                    f"def foo(  {_NOCOVER} - cuda-only: needs gpu",
                    "    x: int,",
                    ") -> int:",
                    "    if x:",
                    f"        return 1  {_NOCOVER} - tpu-only: xla path",
                    f"    return 0  {_NOCOVER.upper()}",
                    "",
                ]
            ),
        )
        findings = audit_pragma_hygiene.scan_file(mixed, "src/mixed.py")
        assert len(findings) == 3
        assert findings[0].lineno == 3
        assert findings[0].is_header_line is True
        assert findings[0].has_valid_tag is True
        assert findings[1].lineno == 7
        assert findings[1].is_header_line is False
        assert findings[1].has_valid_tag is True
        assert findings[2].lineno == 8
        assert findings[2].is_header_line is False
        assert findings[2].has_valid_tag is False


def test_audit_repo_ratchet_and_tag_validation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        _write(root, "src/clean.py", "value = 42\n")
        _write(
            root,
            "src/legacy.py",
            f"if True:\n    pass  {_NOCOVER}\n",
        )
        _write(
            root,
            "src/tagged_bad.py",
            f"def bar():  {_NOCOVER} - gui-mainloop: tk loop\n    return 1\n",
        )
        _write(
            root,
            "src/new_bad.py",
            f"if True:\n    pass  {_NOCOVER} - defensive-unreachable: ok\n",
        )

        # Missing tools/ directory is tolerated; legacy untagged baseline passes
        # when not validating tags globally.
        res_ok = audit_pragma_hygiene.audit_repo(
            root,
            {
                "src/legacy.py": 1,
                "src/removed.py": 2,
                "src/tagged_bad.py": 1,
                "src/new_bad.py": 1,
            },
        )
        assert res_ok.total_files == 4
        assert res_ok.regressions == []
        assert res_ok.tag_violations == []
        assert res_ok.improvements == ["src/removed.py"]

        # Unbaselined new file triggers regression (and valid tag avoids tag error).
        res_new = audit_pragma_hygiene.audit_repo(
            root,
            {"src/legacy.py": 1, "src/tagged_bad.py": 1},
        )
        assert res_new.regressions == ["src/new_bad.py"]
        assert res_new.tag_violations == []

        # tagged_files and --validate-tags catch header placement and missing tag.
        res_tagged = audit_pragma_hygiene.audit_repo(
            root,
            {"src/legacy.py": 1, "src/tagged_bad.py": 1, "src/new_bad.py": 1},
            tagged_files=frozenset({"src/tagged_bad.py"}),
        )
        assert res_tagged.regressions == []
        assert len(res_tagged.tag_violations) == 1
        assert (
            "banned on def/async def/class header line" in res_tagged.tag_violations[0]
        )

        res_all_tags = audit_pragma_hygiene.audit_repo(
            root,
            {"src/legacy.py": 1, "src/tagged_bad.py": 1, "src/new_bad.py": 1},
            validate_tags=True,
        )
        assert len(res_all_tags.tag_violations) == 2
        assert any("invalid tag format" in msg for msg in res_all_tags.tag_violations)


def test_cli_write_baseline_and_ratchet_enforcement(capsys) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        baseline = root / "configs/ci/pragma_hygiene_baseline.json"
        _write(
            root,
            "src/a.py",
            f"if True:\n    x = 1  {_NOCOVER}\n",
        )
        _write(root, "tools/b.py", "y = 2\n")

        # Initial baseline creation requires --allow-increase? No, baseline doesn't exist yet.
        assert (
            audit_pragma_hygiene.main(
                [
                    "--repo-root",
                    str(root),
                    "--baseline",
                    str(baseline),
                    "--write-baseline",
                ]
            )
            == 0
        )
        counts, tagged = audit_pragma_hygiene.load_baseline(baseline)
        assert counts == {"src/a.py": 1}
        assert tagged == frozenset()

        # Passes when matching baseline.
        assert (
            audit_pragma_hygiene.main(
                ["--repo-root", str(root), "--baseline", str(baseline)]
            )
            == 0
        )
        assert (
            audit_pragma_hygiene.main(
                [
                    "--repo-root",
                    str(root),
                    "--baseline",
                    str(baseline),
                    "--validate-tags",
                ]
            )
            == 1
        )
        assert "invalid tag format" in capsys.readouterr().err

        # Adding a second pragma fails both normal audit and --write-baseline.
        _write(
            root,
            "src/a.py",
            f"if True:\n    x = 1  {_NOCOVER}\n    y = 2  {_NOCOVER}\n",
        )
        assert (
            audit_pragma_hygiene.main(
                ["--repo-root", str(root), "--baseline", str(baseline)]
            )
            == 1
        )
        err = capsys.readouterr().err
        assert "[PRAGMA-HYGIENE REGRESSION]" in err
        assert "src/a.py: 1 -> 2" in err

        assert (
            audit_pragma_hygiene.main(
                [
                    "--repo-root",
                    str(root),
                    "--baseline",
                    str(baseline),
                    "--write-baseline",
                ]
            )
            == 1
        )
        assert "Refusing to ratchet baseline UP" in capsys.readouterr().err

        # --allow-increase permits raising the baseline explicitly.
        assert (
            audit_pragma_hygiene.main(
                [
                    "--repo-root",
                    str(root),
                    "--baseline",
                    str(baseline),
                    "--write-baseline",
                    "--allow-increase",
                ]
            )
            == 0
        )

        # Removing all pragmas reports improvement and exits 0.
        _write(root, "src/a.py", "x = 1\n")
        assert (
            audit_pragma_hygiene.main(
                ["--repo-root", str(root), "--baseline", str(baseline)]
            )
            == 0
        )
        assert "Pragma count improved in 1 file(s)" in capsys.readouterr().out


def test_real_repo_pragma_baseline_passes() -> None:
    assert audit_pragma_hygiene.main([]) == 0


def test_multiline_inline_body_header_is_rejected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        path = _write(
            root,
            "src/inline.py",
            f"def f(\n    x: int,\n) -> int: return x  {_NOCOVER} - defensive-unreachable: nope\n",
        )
        findings = audit_pragma_hygiene.scan_file(path, "src/inline.py")
        assert len(findings) == 1
        assert findings[0].is_header_line is True

        single = _write(
            root,
            "src/single.py",
            f"def g() -> int: return 1  {_NOCOVER} - defensive-unreachable: nope\n",
        )
        single_findings = audit_pragma_hygiene.scan_file(single, "src/single.py")
        assert len(single_findings) == 1
        assert single_findings[0].is_header_line is True
