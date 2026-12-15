"""Audit unsupervised acoustic and tempo diversity across prepared StepCOVNet corpora."""

from __future__ import annotations

import pathlib
import sys

_SRC_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from stepcovnet.dataset_prep import acoustic_balance  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(acoustic_balance.main())
