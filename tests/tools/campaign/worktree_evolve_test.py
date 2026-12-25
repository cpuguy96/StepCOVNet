from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import textwrap

import pytest

from stepcovnet.core import ood_firewall
from tools.campaign import campaign_ratchet_archive, worktree_evolve

_GIT_REPO_ENV_VARS: tuple[str, ...] = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)


def _clean_git_env() -> dict[str, str]:
    clean = os.environ.copy()
    for var in _GIT_REPO_ENV_VARS:
        clean.pop(var, None)
    return clean


def _git(repo: pathlib.Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=_clean_git_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return proc.stdout.strip()


def _init_temp_repo(root: pathlib.Path) -> str:
    """Create a real minimal git repo with a Python module and matching unit test."""
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.name", "Test User")
    _git(root, "config", "user.email", "test@example.com")
    (root / "tools").mkdir()
    (root / "tests" / "tools").mkdir(parents=True)
    (root / "tools" / "sample_mod.py").write_text(
        textwrap.dedent(
            """\
            def compute_score(x: int) -> int:
                return x + 1
            """
        ),
        encoding="utf-8",
    )
    (root / "tests" / "tools" / "sample_mod_test.py").write_text(
        textwrap.dedent(
            """\
            import pathlib
            import sys

            sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
            from tools import sample_mod


            def test_compute_score() -> None:
                assert sample_mod.compute_score(4) == 5
            """
        ),
        encoding="utf-8",
    )
    _git(root, "add", ".")
    _git(root, "commit", "-m", "init sample repo")
    return _git(root, "rev-parse", "HEAD")


def _make_diff(
    old_line: str,
    new_line: str,
    rel_path: str = "tools/sample_mod.py",
) -> str:
    return textwrap.dedent(
        f"""\
        diff --git a/{rel_path} b/{rel_path}
        --- a/{rel_path}
        +++ b/{rel_path}
        @@ -1,2 +1,2 @@
         def compute_score(x: int) -> int:
        -    {old_line}
        +    {new_line}
        """
    )


def _list_worktree_paths(repo: pathlib.Path) -> list[str]:
    out = _git(repo, "worktree", "list", "--porcelain")
    return [
        line.removeprefix("worktree ").strip()
        for line in out.splitlines()
        if line.startswith("worktree ")
    ]


def _seed_parent_archive(archive_path: pathlib.Path, base_sha: str) -> str:
    arch = campaign_ratchet_archive.create_empty_archive()
    campaign_ratchet_archive.add_node(
        arch,
        run_id="parent-001",
        parent_id=None,
        hypothesis="baseline",
        axis_family="general",
        phase="baseline",
        status="kept",
        metrics={"id_allpad": 0.70, "id_mg134": 0.65, "adv_stability": 0.90},
        commit_sha=base_sha,
    )
    campaign_ratchet_archive.save_archive(arch, archive_path)
    return "parent-001"


def test_full_cascade_pass_pick_parent_and_archive_cleanup() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        repo = root / "repo"
        repo.mkdir()
        base_sha = _init_temp_repo(repo)
        archive_path = root / "archive.json"
        _seed_parent_archive(archive_path, base_sha)

        patch_file = root / "candidate.diff"
        patch_file.write_text(
            _make_diff("return x + 1", "return x + 1  # improved"),
            encoding="utf-8",
        )
        s1_cmd = [
            sys.executable,
            "-c",
            (
                "import json, os, pathlib; "
                "pathlib.Path(os.environ['WORKTREE_EVOLVE_METRICS_OUT']).write_text("
                "json.dumps({'id_allpad': 0.72}))"
            ),
        ]
        s2_cmd = [
            sys.executable,
            "-c",
            "print('METRICS_JSON:' + '{\"id_mg134\": 0.68}')",
        ]
        adv_cmd = [
            sys.executable,
            "-c",
            "print('METRICS_JSON:' + '{\"adv_stability\": 0.95}')",
        ]
        cfg = worktree_evolve.CascadeConfig(
            repo_root=repo,
            base_ref="HEAD",
            hypothesis="bump ID canary and song-cv",
            run_id="cand-pass-01",
            parent_id=None,  # Auto-selected via pick_parent
            axis_family="decoder",
            phase="phase1_evolve",
            archive_path=archive_path,
            patch_path=patch_file,
            stage1_cmd=s1_cmd,
            stage2_cmd=s2_cmd,
            adversarial_cmd=adv_cmd,
            stage0_timeout_s=60.0,
            promote_on_pass=True,
        )
        result = worktree_evolve.run_cascade(cfg)

        assert result.schema_version == 1
        assert result.status == "promoted"
        assert result.stage_reached == "stage2"
        assert result.parent_id == "parent-001"
        assert result.parent_selection is not None
        assert result.parent_selection["run_id"] == "parent-001"
        assert result.delta_vs_parent == pytest.approx(0.02)
        assert result.metrics == {
            "id_allpad": 0.72,
            "id_mg134": 0.68,
            "adv_stability": 0.95,
        }
        assert result.changed_files == ["tools/sample_mod.py"]
        assert result.worktree_kept is False
        assert result.worktree_path is None
        assert [s.stage for s in result.stages] == [
            "patch",
            "stage0",
            "stage1",
            "stage2",
        ]
        assert all(s.status == "passed" for s in result.stages)
        assert len(_list_worktree_paths(repo)) == 1
        assert "improved" not in (repo / "tools" / "sample_mod.py").read_text(
            encoding="utf-8"
        )

        loaded = campaign_ratchet_archive.load_archive(archive_path)
        node = next(n for n in loaded["nodes"] if n["run_id"] == "cand-pass-01")
        assert node["status"] == "promoted"
        assert node["parent_id"] == "parent-001"
        assert node["metrics"] == result.metrics
        assert node["outer_promotion_gate"] is False

        md = worktree_evolve.format_markdown_summary(result)
        assert "# Worktree Evolve: `cand-pass-01`" in md
        assert "`promoted`" in md
        assert "`stage2`" in md


def test_stage0_fail_fast_falsifies_and_cleans_worktree() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        repo = root / "repo"
        repo.mkdir()
        base_sha = _init_temp_repo(repo)
        archive_path = root / "archive.json"
        _seed_parent_archive(archive_path, base_sha)

        marker = root / "stage1_should_not_run.txt"
        cfg = worktree_evolve.CascadeConfig(
            repo_root=repo,
            hypothesis="break compute_score",
            run_id="cand-fail-s0",
            archive_path=archive_path,
            patch_text=_make_diff("return x + 1", "return x + 999"),
            stage1_cmd=[
                sys.executable,
                "-c",
                f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ran')",
            ],
            stage2_cmd=[sys.executable, "-c", "raise SystemExit(0)"],
            stage0_timeout_s=60.0,
        )
        result = worktree_evolve.run_cascade(cfg)

        assert result.status == "falsified"
        assert result.stage_reached == "stage0"
        assert "[stage=stage0]" in result.failure_reason
        assert not marker.exists()
        assert [s.stage for s in result.stages] == ["patch", "stage0"]
        assert result.stages[-1].status == "failed"
        assert len(_list_worktree_paths(repo)) == 1

        loaded = campaign_ratchet_archive.load_archive(archive_path)
        node = next(n for n in loaded["nodes"] if n["run_id"] == "cand-fail-s0")
        assert node["status"] == "falsified"
        assert "[stage=stage0]" in node["failure_reason"]


def test_stage1_fail_fast_stops_before_stage2() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        repo = root / "repo"
        repo.mkdir()
        base_sha = _init_temp_repo(repo)
        archive_path = root / "archive.json"
        _seed_parent_archive(archive_path, base_sha)

        marker = root / "stage2_ran.txt"
        cfg = worktree_evolve.CascadeConfig(
            repo_root=repo,
            hypothesis="fails canary",
            run_id="cand-fail-s1",
            archive_path=archive_path,
            patch_text=_make_diff("return x + 1", "return x + 1  # canary fail"),
            stage0_cmd=[sys.executable, "-c", "print('ok')"],
            stage1_cmd=[
                sys.executable,
                "-c",
                "import sys; print('boom', file=sys.stderr); raise SystemExit(3)",
            ],
            stage2_cmd=[
                sys.executable,
                "-c",
                f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ran')",
            ],
        )
        result = worktree_evolve.run_cascade(cfg)

        assert result.status == "falsified"
        assert result.stage_reached == "stage1"
        assert "[stage=stage1]" in result.failure_reason
        assert "boom" in result.failure_reason
        assert not marker.exists()
        assert [s.stage for s in result.stages] == ["patch", "stage0", "stage1"]
        assert len(_list_worktree_paths(repo)) == 1


def test_patch_failure_and_stage_timeout_cleanup() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        repo = root / "repo"
        repo.mkdir()
        base_sha = _init_temp_repo(repo)
        archive_path = root / "archive.json"
        _seed_parent_archive(archive_path, base_sha)

        bad_patch_res = worktree_evolve.run_cascade(
            worktree_evolve.CascadeConfig(
                repo_root=repo,
                hypothesis="bad patch",
                run_id="cand-bad-patch",
                archive_path=archive_path,
                patch_text=_make_diff("NONEXISTENT LINE", "return x + 2"),
            )
        )
        assert bad_patch_res.status == "falsified"
        assert bad_patch_res.stage_reached == "patch"
        assert len(_list_worktree_paths(repo)) == 1

        timeout_res = worktree_evolve.run_cascade(
            worktree_evolve.CascadeConfig(
                repo_root=repo,
                hypothesis="slow stage1",
                run_id="cand-timeout-s1",
                archive_path=archive_path,
                allow_noop=True,
                stage0_cmd=[sys.executable, "-c", "print('fast')"],
                stage1_cmd=[sys.executable, "-c", "import time; time.sleep(5)"],
                stage1_timeout_s=0.15,
            )
        )
        assert timeout_res.status == "falsified"
        assert timeout_res.stage_reached == "stage1"
        assert timeout_res.stages[-1].timed_out is True
        assert "timed out" in timeout_res.failure_reason
        assert len(_list_worktree_paths(repo)) == 1


def test_stepping_stone_and_regression_classification() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        repo = root / "repo"
        repo.mkdir()
        base_sha = _init_temp_repo(repo)
        archive_path = root / "archive.json"
        _seed_parent_archive(archive_path, base_sha)

        # Flat primary, improved secondary -> stepping_stone
        stone_res = worktree_evolve.run_cascade(
            worktree_evolve.CascadeConfig(
                repo_root=repo,
                hypothesis="secondary gain only",
                run_id="cand-stone",
                parent_id="parent-001",
                archive_path=archive_path,
                allow_noop=True,
                stage0_cmd=[sys.executable, "-c", "print('ok')"],
                stage1_cmd=[
                    sys.executable,
                    "-c",
                    'print(\'METRICS_JSON:{"id_allpad": 0.70, "id_mg134": 0.69}\')',
                ],
                stage2_cmd=[sys.executable, "-c", "print('ok')"],
            )
        )
        assert stone_res.status == "stepping_stone"
        assert stone_res.delta_vs_parent == pytest.approx(0.0)

        # Regressed primary, no secondary gain -> falsified
        reg_res = worktree_evolve.run_cascade(
            worktree_evolve.CascadeConfig(
                repo_root=repo,
                hypothesis="regresses primary",
                run_id="cand-regress",
                parent_id="parent-001",
                archive_path=archive_path,
                allow_noop=True,
                stage0_cmd=[sys.executable, "-c", "print('ok')"],
                stage1_cmd=[
                    sys.executable,
                    "-c",
                    'print(\'METRICS_JSON:{"id_allpad": 0.68, "id_mg134": 0.64}\')',
                ],
                stage2_cmd=[sys.executable, "-c", "print('ok')"],
            )
        )
        assert reg_res.status == "falsified"
        assert reg_res.delta_vs_parent == pytest.approx(-0.02)

        # Stage 2 skipped (not configured) -> stepping_stone
        partial_res = worktree_evolve.run_cascade(
            worktree_evolve.CascadeConfig(
                repo_root=repo,
                hypothesis="canary only",
                run_id="cand-partial",
                parent_id="parent-001",
                archive_path=archive_path,
                allow_noop=True,
                stage0_cmd=[sys.executable, "-c", "print('ok')"],
                stage1_cmd=[
                    sys.executable,
                    "-c",
                    "print('METRICS_JSON:{\"id_allpad\": 0.73}')",
                ],
            )
        )
        assert partial_res.status == "stepping_stone"
        assert len(_list_worktree_paths(repo)) == 1


def test_keep_winner_retains_worktree_only_on_kept_or_promoted() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        repo = root / "repo"
        repo.mkdir()
        _init_temp_repo(repo)
        archive_path = root / "archive.json"

        def mutate(wt: pathlib.Path) -> None:
            p = wt / "tools" / "sample_mod.py"
            p.write_text(
                p.read_text(encoding="utf-8") + "# mutated\n",
                encoding="utf-8",
            )

        res = worktree_evolve.run_cascade(
            worktree_evolve.CascadeConfig(
                repo_root=repo,
                hypothesis="keep winner",
                run_id="cand-keep",
                archive_path=archive_path,
                stage0_cmd=[sys.executable, "-c", "print('ok')"],
                stage2_cmd=[
                    sys.executable,
                    "-c",
                    "print('METRICS_JSON:{\"id_allpad\": 0.75}')",
                ],
                keep_winner=True,
                promote_on_pass=True,
            ),
            mutate_fn=mutate,
        )
        try:
            assert res.status == "promoted"
            assert res.worktree_kept is True
            assert res.worktree_path is not None
            wt_path = pathlib.Path(res.worktree_path)
            assert wt_path.is_dir()
            assert "# mutated" in (wt_path / "tools" / "sample_mod.py").read_text(
                encoding="utf-8"
            )
            assert len(_list_worktree_paths(repo)) == 2
        finally:
            if res.worktree_path:
                wt_path = pathlib.Path(res.worktree_path)
                subprocess.run(
                    ["git", "worktree", "remove", "--force", str(wt_path)],
                    cwd=str(repo),
                    env=_clean_git_env(),
                    check=False,
                )
                subprocess.run(
                    ["git", "worktree", "prune"],
                    cwd=str(repo),
                    env=_clean_git_env(),
                    check=False,
                )


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"eval_args": ("data/ood_multigenre/training_index_clean.json",)},
        {"eval_args": ("eval_e2e_multigenre.json",)},
        {"stage2_cmd": ["python", "eval.py", "--suite=Cute"]},
        {"stage1_cmd": "python eval.py --dataset sweet_arrows"},
        {"adversarial_cmd": ["python", "adv.py", "--manifest", "blind_mg/index.json"]},
        {"target_axis": "ood_f1"},
        {"primary_metric": "cute_f1"},
    ],
)
def test_blind_ood_firewall_rejects_inputs_before_worktree(
    bad_kwargs: dict[str, object],
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        repo = root / "repo"
        repo.mkdir()
        _init_temp_repo(repo)
        archive_path = root / "archive.json"
        cfg = worktree_evolve.CascadeConfig(
            repo_root=repo,
            hypothesis="should be blocked",
            run_id="cand-ood",
            archive_path=archive_path,
            allow_noop=True,
            **bad_kwargs,  # type: ignore[arg-type]
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            worktree_evolve.run_cascade(cfg)
        assert not archive_path.exists()
        assert len(_list_worktree_paths(repo)) == 1


def test_blind_ood_firewall_rejects_stage_emitted_payload_and_cleans_up() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        repo = root / "repo"
        repo.mkdir()
        _init_temp_repo(repo)
        archive_path = root / "archive.json"

        cfg = worktree_evolve.CascadeConfig(
            repo_root=repo,
            hypothesis="sneaky stage payload",
            run_id="cand-ood-payload",
            archive_path=archive_path,
            allow_noop=True,
            stage0_cmd=[sys.executable, "-c", "print('ok')"],
            stage1_cmd=[
                sys.executable,
                "-c",
                (
                    "import json; print('METRICS_JSON:' + json.dumps({"
                    "'id_allpad': 0.80, "
                    "'metadata': {'training_index_paths': ['data/ood_multigenre/index.json']}"
                    "}))"
                ),
            ],
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            worktree_evolve.run_cascade(cfg)
        assert not archive_path.exists()
        assert len(_list_worktree_paths(repo)) == 1


def test_cli_with_spec_outputs_and_ood_exit_code(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        repo = root / "repo"
        repo.mkdir()
        _init_temp_repo(repo)
        archive_path = root / "archive.json"
        out_json = root / "report.json"
        out_md = root / "report.md"
        spec_path = root / "spec.json"
        spec_path.write_text(
            json.dumps(
                {
                    "repo_root": str(repo),
                    "archive_path": str(archive_path),
                    "hypothesis": "cli spec dry run",
                    "run_id": "cli-001",
                    "allow_noop": True,
                    "eval_args": ["data/id_allpad/index.json"],
                    "stage0_cmd": [sys.executable, "-c", "print('s0')"],
                    "stage1_cmd": [
                        sys.executable,
                        "-c",
                        "print('METRICS_JSON:{\"id_allpad\": 0.71}')",
                    ],
                    "stage2_cmd": [sys.executable, "-c", "print('s2')"],
                }
            ),
            encoding="utf-8",
        )
        rc = worktree_evolve.main(
            [
                "--spec",
                str(spec_path),
                "--output-json",
                str(out_json),
                "--output-md",
                str(out_md),
            ]
        )
        assert rc == 0
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["schema_version"] == 1
        assert payload["run_id"] == "cli-001"
        assert payload["status"] == "kept"
        assert out_md.is_file()
        assert "cli-001" in out_md.read_text(encoding="utf-8")
        assert json.loads(capsys.readouterr().out)["run_id"] == "cli-001"

        bad_spec = root / "bad_spec.json"
        bad_spec.write_text(
            json.dumps({"manifest": "data/sweet_arrows/index.json"}), encoding="utf-8"
        )
        bad_rc = worktree_evolve.main(["--spec", str(bad_spec), "--no-archive"])
        assert bad_rc == 2
        assert "Blind OOD firewall" in capsys.readouterr().err


def test_worktree_evolve_remaining_edge_branches() -> None:
    from unittest import mock

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        repo = root / "repo"
        repo.mkdir()
        _init_temp_repo(repo)
        # Primary metric blind OOD firewall error (both primary & defense-in-depth guard).
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            worktree_evolve._validate_config_firewall(
                worktree_evolve.CascadeConfig(repo_root=repo, primary_metric="cute_f1")
            )
        with (
            mock.patch.object(
                ood_firewall,
                "assert_inner_search_allowed",
                return_value=None,
                autospec=True,
            ),
            pytest.raises(
                ood_firewall.BlindOODFirewallError,
                match=r"\[primary_metric\] Blind OOD metric",
            ),
        ):
            worktree_evolve.run_cascade(
                worktree_evolve.CascadeConfig(repo_root=repo, primary_metric="cute_f1")
            )
        # _generate_run_id & _resolve_parent ValueError when archive cannot pick parent.
        rid = worktree_evolve._generate_run_id(
            worktree_evolve.CascadeConfig(hypothesis="h")
        )
        assert rid.startswith("evolve-")
        with mock.patch.object(
            worktree_evolve.campaign_ratchet_archive,
            "pick_parent",
            side_effect=ValueError("none"),
            autospec=True,
        ):
            pid, sel, pm = worktree_evolve._resolve_parent(
                {"nodes": [{"run_id": "x"}]}, worktree_evolve.CascadeConfig()
            )
            assert pid is None and sel is None and pm == {}

        # _apply_mutation: no mutation without allow_noop, missing patch_path, bad patch_path,
        # mutate_fn raising, mutate_cmd failing.
        assert (
            worktree_evolve._apply_mutation(
                repo, worktree_evolve.CascadeConfig(), None
            ).status
            == "failed"
        )
        assert (
            worktree_evolve._apply_mutation(
                repo, worktree_evolve.CascadeConfig(patch_path=root / "no.diff"), None
            ).status
            == "failed"
        )
        bad_diff = root / "bad.diff"
        bad_diff.write_text("not a diff\n", encoding="utf-8")
        assert (
            worktree_evolve._apply_mutation(
                repo, worktree_evolve.CascadeConfig(patch_path=bad_diff), None
            ).status
            == "failed"
        )
        assert (
            worktree_evolve._apply_mutation(
                repo,
                worktree_evolve.CascadeConfig(),
                lambda _wt: (_ for _ in ()).throw(RuntimeError("boom")),
            ).status
            == "failed"
        )
        assert (
            worktree_evolve._apply_mutation(
                repo,
                worktree_evolve.CascadeConfig(
                    mutate_cmd=[sys.executable, "-c", "raise SystemExit(1)"]
                ),
                None,
            ).status
            == "failed"
        )

        # Invalid base_ref raises ValueError.
        with pytest.raises(ValueError, match="Cannot resolve base_ref"):
            worktree_evolve.run_cascade(
                worktree_evolve.CascadeConfig(
                    repo_root=repo, base_ref="no-such-ref", archive_path=None
                )
            )
        # git worktree add failure cleans up tmp_parent and raises ValueError.
        with (
            mock.patch.object(
                worktree_evolve.worktree_evolve_helpers,
                "run_git",
                side_effect=[
                    subprocess.CompletedProcess([], 0, "abc\n", ""),
                    subprocess.CompletedProcess([], 1, "", "wt add fail"),
                ],
                autospec=True,
            ),
            pytest.raises(ValueError, match="git worktree add failed"),
        ):
            worktree_evolve.run_cascade(
                worktree_evolve.CascadeConfig(repo_root=repo, archive_path=None)
            )
        # Direct mutate_cmd passing branch + main without output files.
        ok_mut = worktree_evolve._apply_mutation(
            repo,
            worktree_evolve.CascadeConfig(
                mutate_cmd=[sys.executable, "-c", "print('ok')"]
            ),
            None,
        )
        assert ok_mut.status == "passed"
        rc_no_out = worktree_evolve.main(
            [
                "--repo-root",
                str(repo),
                "--no-archive",
                "--allow-noop",
                "--hypothesis",
                "no out files",
                "--format",
                "markdown",
            ]
        )
        assert rc_no_out == 0
