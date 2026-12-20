from __future__ import annotations

import pathlib

from stepcovnet.e2e_eval import cli as e2e_cli
from stepcovnet.e2e_eval import eval_cli


def test_eval_cli_cache_dir_defaults_to_auto() -> None:
    args = eval_cli.build_parser().parse_args(["--training_index_paths", "dummy.json"])
    assert args.cache_dir == "auto"


def test_resolve_cli_cache_dir_auto_uses_repo_s1_cache_for_data_manifests(
    tmp_path: pathlib.Path,
) -> None:
    repo = tmp_path / "repo"
    manifest = repo / "data" / "multigenre" / "training_index_standard.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"songs": []}\n', encoding="utf-8")

    expected = str(repo.resolve() / "experiments" / "e2e" / "_s1_cache")
    assert (
        e2e_cli.resolve_cli_cache_dir("auto", [str(manifest)], repo_root=repo, cwd=repo)
        == expected
    )
    assert (
        e2e_cli.resolve_cli_cache_dir(
            "auto",
            ["data/multigenre/training_index_standard.json"],
            repo_root=repo,
            cwd=repo,
        )
        == expected
    )


def test_resolve_cli_cache_dir_auto_supports_worktree_symlinks_and_cwd_isolation(
    tmp_path: pathlib.Path,
) -> None:
    main_repo = tmp_path / "main_repo"
    real_pack = main_repo / "data" / "multigenre"
    real_pack.mkdir(parents=True)
    (real_pack / "training_index_standard.json").write_text(
        '{"songs": []}\n', encoding="utf-8"
    )

    worktree = tmp_path / "wt_1"
    (worktree / "data").mkdir(parents=True)
    (worktree / "data" / "multigenre").symlink_to(real_pack)

    expected_wt = str(worktree / "experiments" / "e2e" / "_s1_cache")
    assert (
        e2e_cli.resolve_cli_cache_dir(
            "auto",
            ["data/multigenre/training_index_standard.json"],
            repo_root=worktree,
            cwd=worktree,
        )
        == expected_wt
    )

    # Running from an external CWD with a same-named relative data/ file must NOT
    # contaminate the repo cache.
    external_dir = tmp_path / "external_run"
    ext_manifest = external_dir / "data" / "multigenre" / "training_index_standard.json"
    ext_manifest.parent.mkdir(parents=True)
    ext_manifest.write_text('{"songs": []}\n', encoding="utf-8")
    assert (
        e2e_cli.resolve_cli_cache_dir(
            "auto",
            ["data/multigenre/training_index_standard.json"],
            repo_root=worktree,
            cwd=external_dir,
        )
        is None
    )


def test_resolve_cli_cache_dir_auto_disabled_for_external_or_missing_manifests(
    tmp_path: pathlib.Path,
) -> None:
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    external = tmp_path / "external_manifest.json"
    external.write_text('{"songs": []}\n', encoding="utf-8")

    assert (
        e2e_cli.resolve_cli_cache_dir("auto", [str(external)], repo_root=repo) is None
    )
    assert (
        e2e_cli.resolve_cli_cache_dir(
            "auto", ["data/missing/training_index.json"], repo_root=repo
        )
        is None
    )
    assert e2e_cli.resolve_cli_cache_dir("auto", [], repo_root=repo) is None


def test_resolve_cli_cache_dir_explicit_disable_and_override(
    tmp_path: pathlib.Path,
) -> None:
    repo = tmp_path / "repo"
    manifest = repo / "data" / "pack" / "training_index.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"songs": []}\n', encoding="utf-8")

    for disable_token in ("", "none", "NONE", "off", "false"):
        assert (
            e2e_cli.resolve_cli_cache_dir(
                disable_token, [str(manifest)], repo_root=repo
            )
            is None
        )
    assert (
        e2e_cli.resolve_cli_cache_dir(
            "_tmp/custom_cache", [str(manifest)], repo_root=repo
        )
        == "_tmp/custom_cache"
    )
