"""Audit prepared StepMania packs for bandwidth, Null/ITG2 sync, and zero leakage."""

from __future__ import annotations

import pathlib
import sys

_SRC_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from stepcovnet.dataset_prep import pack_audit_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(pack_audit_cli.main())
