import pathlib
import sys
import unittest
from unittest import mock

from stepcovnet.generator import ui_app as generate_ui


class RetiredTkCallbacksCompatTest(unittest.TestCase):
    def test_no_tkinter_imported_by_ui_app(self) -> None:
        source_path = generate_ui.__file__
        assert source_path is not None
        text = pathlib.Path(source_path).read_text(encoding="utf-8")
        self.assertNotIn("import tkinter", text)
        self.assertNotIn("from tkinter", text)

    def test_main_delegates_to_desktop_window(self) -> None:
        with mock.patch.object(
            generate_ui.desktop_window,
            "launch_desktop_studio",
            return_value=0,
            autospec=True,
        ) as m_launch:
            rc = generate_ui.main()
        self.assertEqual(rc, 0)
        m_launch.assert_called_once_with()

    def test_frozen_stream_fallback_handles_only_stdout_or_stderr(self) -> None:
        saved = (sys.stdout, sys.stderr)
        try:
            sys.stdout = None
            sys.stderr = saved[1]
            generate_ui._ensure_stdout_stderr_for_frozen()
            self.assertIsNotNone(sys.stdout)
            generate_ui._close_stdout_stderr_fallbacks()

            sys.stdout = saved[0]
            sys.stderr = None
            generate_ui._ensure_stdout_stderr_for_frozen()
            self.assertIsNotNone(sys.stderr)
            generate_ui._close_stdout_stderr_fallbacks()
        finally:
            sys.stdout, sys.stderr = saved


if __name__ == "__main__":
    unittest.main()
