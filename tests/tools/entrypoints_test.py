"""Verify ``[project.scripts]`` console entrypoints resolve to callables."""

from __future__ import annotations

import importlib
import pathlib
import tomllib
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


class ProjectScriptsEntrypointsTest(unittest.TestCase):
    def test_all_console_entrypoints_resolve_to_callables(self) -> None:
        pyproject = tomllib.loads(
            (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        scripts_map = pyproject.get("project", {}).get("scripts", {})
        self.assertGreater(len(scripts_map), 0)
        for name, target in scripts_map.items():
            with self.subTest(entrypoint=name, target=target):
                mod_name, _, attr_name = str(target).partition(":")
                self.assertTrue(mod_name and attr_name, target)
                mod = importlib.import_module(mod_name)
                fn = getattr(mod, attr_name)
                self.assertTrue(callable(fn), target)
