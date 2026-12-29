"""HTML shell loader for the StepCOVNet Precision Telemetry v2 live dashboard."""

from __future__ import annotations

import pathlib

ASSETS_DIR = pathlib.Path(__file__).resolve().parent / "live_dashboard_assets"


def render_dashboard_html(
    *,
    assets_dir: pathlib.Path = ASSETS_DIR,
    inline: bool = False,
) -> str:
    """Return the live dashboard HTML document from static assets.

    Args:
        assets_dir: Directory containing `index.html`, `styles.css`, and JS bundles.
        inline: If True, inline CSS and JS directly into the HTML document.

    Returns:
        HTML string ready to serve.
    """
    html = (assets_dir / "index.html").read_text(encoding="utf-8")
    if not inline:
        return html
    css = (assets_dir / "styles.css").read_text(encoding="utf-8")
    js_parts = [
        (assets_dir / name).read_text(encoding="utf-8")
        for name in ("charts.js", "views.js", "app.js")
    ]
    html = html.replace(
        '<link rel="stylesheet" href="/assets/styles.css" />',
        f"<style>\n{css}\n</style>",
    )
    script_tags = (
        '  <script src="/assets/charts.js"></script>\n'
        '  <script src="/assets/views.js"></script>\n'
        '  <script src="/assets/app.js"></script>'
    )
    combined_js = "\n".join(js_parts)
    return html.replace(script_tags, f"  <script>\n{combined_js}\n  </script>")
