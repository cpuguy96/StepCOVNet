"""Static JS bundle loader for backwards-compatible ``DASHBOARD_JS`` imports."""

from __future__ import annotations

import pathlib

_ASSETS_DIR = pathlib.Path(__file__).resolve().parent / "live_dashboard_assets"


def load_dashboard_js(assets_dir: pathlib.Path = _ASSETS_DIR) -> str:
    """Concatenate the offline dashboard JavaScript bundles in load order.

    Args:
        assets_dir: Directory containing `charts.js`, `views.js`, and `app.js`.

    Returns:
        Combined JavaScript source string.
    """
    return "\n".join(
        (assets_dir / name).read_text(encoding="utf-8")
        for name in ("charts.js", "views.js", "app.js")
    )
