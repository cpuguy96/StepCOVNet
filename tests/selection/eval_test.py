"""Mirrored fast unit tests for ``stepcovnet.selection.eval``."""

from __future__ import annotations

import unittest

from stepcovnet.selection import eval as selection_eval


class SelectionEvalModuleTest(unittest.TestCase):
    def test_public_all_and_parser(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in selection_eval.__all__))
        for sym in selection_eval.__all__:
            self.assertTrue(hasattr(selection_eval, sym), msg=sym)
        parser = selection_eval.build_eval_parser()
        args = parser.parse_args(["--checkpoint", "model.pt", "--split", "val"])
        self.assertEqual(args.checkpoint, "model.pt")
        self.assertEqual(args.split, "val")
        with self.assertRaises(SystemExit) as ctx:
            selection_eval.main([])
        self.assertEqual(ctx.exception.code, 2)
