from __future__ import annotations

import io
import pathlib
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from tools.ci import audit_workflows

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _scan(
    text: str, rel: str = ".github/workflows/t.yml"
) -> list[audit_workflows.WorkflowFinding]:
    """Write ``text`` to a temp file and return findings from ``scan_workflow_file``."""
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "t.yml"
        p.write_text(text, encoding="utf-8")
        return audit_workflows.scan_workflow_file(p, rel)


def _rules(text: str) -> list[str]:
    """Return finding rule IDs produced by scanning ``text``."""
    return [f.rule for f in _scan(text)]


class AuditWorkflowsTest(unittest.TestCase):
    """Verify every security check, edge case, and CLI entrypoint."""

    def test_live_repo_workflows_clean_and_cli_launcher(self) -> None:
        result = audit_workflows.audit_repo(_REPO_ROOT)
        self.assertGreaterEqual(result.total_files, 4)
        self.assertEqual(result.findings, [])
        proc = subprocess.run(
            [sys.executable, str(_REPO_ROOT / "scripts" / "audit_workflows.py")],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("[WORKFLOW-SECURITY] OK: 0 violations", proc.stdout)

    def test_invalid_yaml_missing_dir_and_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self.assertEqual(audit_workflows.audit_repo(root).total_files, 0)
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                self.assertEqual(audit_workflows.main(["--repo-root", str(root)]), 0)
            self.assertIn("OK: 0 violations", out_buf.getvalue())

            wf_dir = root / ".github" / "workflows"
            wf_dir.mkdir(parents=True)
            (wf_dir / "bad.yml").write_text("on: [push\n", encoding="utf-8")
            (wf_dir / "list.yaml").write_text("- item\n", encoding="utf-8")
            (wf_dir / "README.txt").write_text("ignore", encoding="utf-8")
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                self.assertEqual(audit_workflows.main(["--repo-root", str(root)]), 1)
            self.assertIn("invalid-yaml", err_buf.getvalue())
            self.assertIn("Failed: 2 violation(s)", err_buf.getvalue())

            # Unreadable path (directory) and invalid UTF-8 bytes return invalid-yaml.
            os_err = audit_workflows.scan_workflow_file(root, "dir.yml")
            self.assertEqual([f.rule for f in os_err], ["invalid-yaml"])
            bin_file = wf_dir / "nonutf8.yml"
            bin_file.write_bytes(b"\xff\xfe\x00")
            utf_err = audit_workflows.scan_workflow_file(bin_file, "nonutf8.yml")
            self.assertEqual([f.rule for f in utf_err], ["invalid-yaml"])

    def test_permissions_checks(self) -> None:
        self.assertEqual(
            _rules("on: push\npermissions: write-all\njobs:\n  b:\n    steps: []\n"),
            ["missing-permissions"],
        )
        self.assertEqual(
            _rules("on: [push, pull_request]\njobs:\n  b:\n    steps: []\n"),
            ["missing-permissions"],
        )
        self.assertEqual(_rules("on: 123\njobs: {}\n"), ["missing-permissions"])
        self.assertEqual(
            _rules("on: push\njobs:\n  bad: not-a-dict\n"),
            ["missing-permissions"],
        )
        self.assertEqual(
            _rules(
                "on: push\npermissions:\n  contents: read\n"
                "jobs:\n  b:\n    permissions: read-all\n    steps:\n      - not-a-step\n"
            ),
            ["missing-permissions"],
        )
        self.assertEqual(
            _rules(
                "on: push\njobs:\n  b:\n    permissions:\n      contents: read\n"
                "    steps:\n      - uses: ./local\n      - uses: docker://alpine:3\n"
            ),
            [],
        )

    def test_action_pinning_and_node24_floors(self) -> None:
        wf = """\
on: push
permissions:
  contents: read
jobs:
  reusable:
    uses: org/repo/.github/workflows/ci.yml@main
  build:
    steps:
      - uses: actions/checkout
      - uses: actions/checkout@
      - uses: actions/checkout@master
      - uses: actions/checkout@refs/heads/dev
      - uses: actions/checkout@v4
      - uses: actions/checkout/sub@refs/tags/v4.2.0
      - uses: actions/setup-node@v4
      - uses: actions/setup-python@v5
      - uses: actions/checkout@0123456789abcdef0123456789abcdef01234567
      - uses: actions/checkout@v7
      - uses: custom/tool@v1
      - uses: single-segment@v1
"""
        self.assertEqual(
            _rules(wf),
            [
                "unpinned-action",
                "unpinned-action",
                "unpinned-action",
                "unpinned-action",
                "unpinned-action",
                "deprecated-node20-action",
                "deprecated-node20-action",
                "deprecated-node20-action",
                "deprecated-node20-action",
            ],
        )

    def test_workflow_run_branches_repo_guard_and_checkout(self) -> None:
        # Missing branches, wildcard branches, non-dict workflow_run, missing guard.
        self.assertIn(
            "untrusted-checkout",
            _rules(
                "on:\n  workflow_run:\n    workflows: [CI]\npermissions:\n  contents: read\njobs:\n  j:\n    steps: []\n"
            ),
        )
        self.assertIn(
            "untrusted-checkout",
            _rules(
                "on:\n  workflow_run:\n    branches: ['*']\npermissions:\n  contents: read\njobs:\n  j:\n    steps: []\n"
            ),
        )
        self.assertIn(
            "untrusted-checkout",
            _rules(
                "on:\n  workflow_run: null\npermissions:\n  contents: read\njobs: {}\n"
            ),
        )

        # Valid workflow_run with single string branch, parenthesized reversed guard,
        # needs inheritance (str + list), and safe head_sha checkout.
        safe_wr = """\
on:
  workflow_run:
    workflows: [CI]
    branches: master
permissions:
  contents: read
jobs:
  gate:
    if: ${{ (github.repository == github.event.workflow_run.head_repository.full_name && github.event.workflow_run.conclusion != 'cancelled') }}
    steps:
      - uses: actions/checkout@v7
        with:
          ref: ${{ github.event.workflow_run.head_sha }}
          fetch-depth: 0
          repository: null
  child1:
    needs: gate
    if: ${{ success() }}
    steps:
      - uses: actions/checkout@v7
        with:
          ref: main
  child2:
    needs: [missing, gate]
    if: needs.gate.outputs.channel != 'none'
    steps:
      - uses: actions/checkout@v7
"""
        self.assertEqual(_rules(safe_wr), [])

        # Bypasses: ||, !, always() breaking inheritance, cyclic needs, mixed trigger,
        # and untrusted ref/repository checkout.
        bad_wr = """\
on:
  workflow_run:
    workflows: [CI]
    branches: [master]
  workflow_dispatch:
permissions:
  contents: read
jobs:
  or_guard:
    if: github.event.workflow_run.head_repository.full_name == github.repository || true
    steps:
      - uses: actions/checkout@v7
        with:
          ref: ${{ github.event.workflow_run.head_sha }}
  neg_guard:
    if: "!false"
    needs: ok_gate
    steps: []
  always_child:
    if: always()
    needs: ok_gate
    steps: []
  cyc_a:
    needs: cyc_b
    steps: []
  cyc_b:
    needs: cyc_a
    steps: []
  ok_gate:
    if: github.event.workflow_run.head_repository.full_name == github.repository
    steps:
      - uses: actions/checkout@v7
        with:
          ref: ${{ inputs['target_ref'] }}
          repository: ${{ env.FORK_REPO }}
  no_needs:
    if: github.ref == 'refs/heads/master'
    steps: []
"""
        findings = _scan(bad_wr)
        scopes = {f.scope for f in findings}
        self.assertIn("jobs.or_guard", scopes)
        self.assertIn("jobs.neg_guard", scopes)
        self.assertIn("jobs.always_child", scopes)
        self.assertIn("jobs.cyc_a", scopes)
        self.assertIn("jobs.cyc_b", scopes)
        self.assertIn("jobs.no_needs", scopes)
        self.assertTrue(
            any(
                "or_guard" in f.scope and f.rule == "untrusted-checkout"
                for f in findings
            )
        )
        self.assertTrue(
            any("ok_gate" in f.scope and "target_ref" in f.message for f in findings)
        )
        self.assertTrue(
            any("ok_gate" in f.scope and "FORK_REPO" in f.message for f in findings)
        )

        # Non-privileged trigger allows dynamic ref on actions/checkout.
        self.assertEqual(
            _rules(
                "on: push\npermissions:\n  contents: read\njobs:\n  j:\n    steps:\n"
                "      - uses: actions/checkout@v7\n        with:\n          ref: ${{ steps.x.outputs.sha }}\n"
            ),
            [],
        )

    def test_script_injection_env_taint_and_shell_checkouts(self) -> None:
        wf = """\
on: [pull_request_target]
permissions:
  contents: read
env:
  WF_BAD: ${{ github.event['issue']['title'] }}
  WF_SAFE: ${{ github.sha }}
jobs:
  j:
    env:
      JOB_CHAIN: ${{ env.WF_BAD }}
      PR_REF: refs/pull/42/head
    steps:
      - name: Direct and quoted exprs
        run: |
          echo "${{ 'a''b}}' }}"
          echo "${{ github.event.pull_request.title }}"
          echo "${{ env.JOB_CHAIN }}"
          echo "${{ toJSON(env) }}"
          echo "${{ github.sha }}"
      - name: Unclosed expr ignored safely
        run: echo "${{ unclosed"
      - name: Override untaints inner key
        env:
          WF_BAD: safe
          JOB_CHAIN: safe
          PR_REF: safe
        run: |
          echo "${{ env.WF_BAD }}"
          echo "${{ toJSON(env) }}"
      - name: Github script
        uses: actions/github-script@v7
        with:
          script: "console.log('${{ inputs.msg }}')"
          result-encoding: string
      - name: Shell git checkout literal
        run: |
          # git checkout refs/pull/1/head (comment ignored)
          git -C my-repo fetch origin refs/pull/9/head
      - name: Shell gh checkout via env
        run: gh pr checkout "$PR_REF"
      - name: Shell git checkout via expr
        run: git checkout "${{ github.head_ref }}"
      - name: Safe git checkout static branch
        run: git checkout main
      - name: Safe git checkout with unrelated tainted echo
        env:
          CHANNEL: ${{ inputs.channel }}
        run: |
          echo "$CHANNEL"
          git fetch origin --tags
      - name: Safe git diff
        run: git diff --quiet HEAD~1 HEAD
"""
        findings = _scan(wf)
        by_rule: dict[str, list[str]] = {}
        for f in findings:
            by_rule.setdefault(f.rule, []).append(f.scope)
        self.assertEqual(len(by_rule["script-injection"]), 5)
        self.assertEqual(len(by_rule["untrusted-checkout"]), 3)
        self.assertNotIn(
            "jobs.j.Override untaints inner key", by_rule["script-injection"]
        )
        self.assertNotIn(
            "jobs.j.Safe git checkout static branch", by_rule["untrusted-checkout"]
        )
        self.assertNotIn(
            "jobs.j.Safe git checkout with unrelated tainted echo",
            by_rule["untrusted-checkout"],
        )
        self.assertNotIn("jobs.j.Safe git diff", by_rule["untrusted-checkout"])

        # Non-dict github-script `with` + non-privileged shell git fetch.
        self.assertEqual(
            _rules(
                "on: push\npermissions:\n  contents: read\njobs:\n  j:\n    steps:\n"
                "      - uses: actions/github-script@v7\n      - run: git fetch origin refs/pull/1/head\n"
            ),
            [],
        )

    def test_npm_audit_strict_single_command_allowlist(self) -> None:
        def _npm_rules(
            audit_step_yaml: str,
            *,
            install_cmd: str = "npm --prefix web-app ci",
            job_extra: str = "",
        ) -> list[str]:
            wf = (
                "on: push\npermissions:\n  contents: read\njobs:\n  web:\n"
                f"{job_extra}"
                "    steps:\n"
                f"      - run: {install_cmd}\n"
                f"{audit_step_yaml}"
            )
            return _rules(wf)

        # Valid dedicated single-command blocking steps pass.
        for valid_step in (
            "      - run: npm audit\n",
            "      - run: |\n          # Security gate\n          npm audit --audit-level=moderate\n",
            "      - if: ${{ success() }}\n        continue-on-error: false\n        run: npm --prefix web audit --audit-level high --omit=dev --json -ws --production\n",
            "      - if: true\n        run: npm.cmd -C web -ws run audit\n",
            "      - env:\n          npm_config_audit_level: null\n        run: npm audit\n",
            "      - run: npm.exe --workspace=web --prefix=web audit\n",
        ):
            self.assertEqual(_npm_rules(valid_step), [], valid_step)

        # Echoing npm install does NOT require npm audit.
        self.assertEqual(
            _rules(
                "on: push\npermissions:\n  contents: read\njobs:\n  j:\n    steps:\n"
                "      - run: |\n          # npm ci\n          echo 'Run npm install locally'\n"
            ),
            [],
        )

        # Every shell-grammar / flag / YAML bypass fails closed cleanly!
        for bad_step in (
            "",
            "      - continue-on-error: true\n        run: npm audit\n",
            "      - continue-on-error: ${{ inputs.allow_fail }}\n        run: npm audit\n",
            "      - if: failure()\n        run: npm audit\n",
            "      - if: ''\n        run: npm audit\n",
            "      - env:\n          npm_config_audit_level: none\n        run: npm audit\n",
            "      - env:\n          npm_config_audit_level: ${{ inputs.level }}\n        run: npm audit\n",
            "      - run: npm audit || true\n",
            "      - run: |\n          set +e\n          npm audit\n",
            "      - run: |\n          cat <<'EOF'\n          npm audit\n          EOF\n",
            "      - run: '<# comment #> npm audit'\n",
            "      - run: npm audit ^\n",
            "      - run: npm audit ${{ github.sha }}\n",
            "      - run: 'npm audit \"unclosed'\n",
            "      - run: npx npm audit\n",
            "      - run: npm\n",
            "      - run: npm --unknown audit\n",
            "      - run: npm --prefix -ws audit\n",
            "      - run: npm --prefix= audit\n",
            "      - run: npm test\n",
            "      - run: npm run build\n",
            "      - run: npm run audit --extra\n",
            "      - run: npm audit --audit-level=none\n",
            "      - run: npm audit --audit-level none\n",
            "      - run: npm audit --dry-run\n",
            "      - run: npm audit --help\n",
            "      - run: npm audit fix\n",
        ):
            self.assertEqual(_npm_rules(bad_step), ["missing-npm-audit"], bad_step)

        # Job-level continue-on-error also fails closed.
        self.assertEqual(
            _npm_rules(
                "      - run: npm audit\n", job_extra="    continue-on-error: true\n"
            ),
            ["missing-npm-audit"],
        )


if __name__ == "__main__":
    unittest.main()
