r"""Build the standalone Generator UI executable with PyInstaller.

Run from anywhere; uses the project root (parent of scripts/). Requires
stepcovnet and pyinstaller installed (e.g. pip install -e . && pip install .[build]).

Usage:
    python scripts/build_generate_ui_binary.py
"""

import os
import pathlib
import subprocess
import sys


def main() -> None:
    project_root = pathlib.Path(__file__).resolve().parents[1]
    spec_path = project_root / "scripts" / "generate_ui.spec"

    if not spec_path.is_file():
        print(f"Spec file not found: {spec_path}", file=sys.stderr)
        sys.exit(1)

    os.chdir(project_root)
    result = subprocess.run(
        [sys.executable, "-m", "PyInstaller", str(spec_path)],
        cwd=project_root,
    )
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
