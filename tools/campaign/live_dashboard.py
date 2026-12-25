"""Live localhost dashboard server for StepCOVNet autoresearch campaigns.

Reads disk-verified E2E evaluations (``experiments/e2e/*/eval_e2e.json``),
swarm burn telemetry (``_tmp/latest_burn.json``), meta-harness history
(``_tmp/meta_history.jsonl``), and background-polled Colab lane status
(``scripts/colab_probe.sh``), serving a live auto-refreshing UI.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from tools.campaign.live_dashboard_data import (
    DEFAULT_DEADLINE_ISO,
    build_state_payload,
    parse_colab_probe,
)
from tools.campaign.live_dashboard_ui import render_dashboard_html

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


class _ColabProbeCache:
    """Background-refreshed cache of live Colab GPU/TPU lane status."""

    def __init__(self, repo_root: pathlib.Path, interval_sec: float = 60.0) -> None:
        self._repo_root = repo_root
        self._interval_sec = interval_sec
        self._lock = threading.Lock()
        self._lanes: list[dict[str, Any]] = []
        self._updated_utc: str = ""
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _probe_once(self) -> None:
        script = self._repo_root / "scripts" / "colab_probe.sh"
        if not script.is_file():
            return
        try:
            proc = subprocess.run(
                ["bash", str(script)],
                cwd=str(self._repo_root),
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
            lanes = parse_colab_probe(proc.stdout)
            now_iso = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            with self._lock:
                self._lanes = lanes
                self._updated_utc = now_iso
        except (OSError, subprocess.SubprocessError):
            pass

    def _loop(self) -> None:
        while True:
            self._probe_once()
            time.sleep(self._interval_sec)

    def snapshot(self) -> tuple[list[dict[str, Any]], str]:
        with self._lock:
            return list(self._lanes), self._updated_utc


def make_handler(
    repo_root: pathlib.Path,
    deadline_iso: str,
    probe_cache: _ColabProbeCache,
) -> type[BaseHTTPRequestHandler]:
    """Build an HTTP request handler bound to ``repo_root`` and ``probe_cache``."""
    html_bytes = render_dashboard_html().encode("utf-8")

    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if path == "/api/state":
                lanes, lanes_utc = probe_cache.snapshot()
                payload = build_state_payload(
                    repo_root,
                    deadline_iso=deadline_iso,
                    lanes=lanes,
                    lanes_updated_utc=lanes_utc,
                )
                body = json.dumps(payload).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return DashboardHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run StepCOVNet live localhost dashboard."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--deadline", default=DEFAULT_DEADLINE_ISO)
    parser.add_argument("--probe-interval", type=float, default=60.0)
    args = parser.parse_args(argv)

    probe_cache = _ColabProbeCache(
        REPO_ROOT, interval_sec=max(15.0, float(args.probe_interval))
    )
    handler_cls = make_handler(REPO_ROOT, args.deadline, probe_cache)
    server = ThreadingHTTPServer((args.host, int(args.port)), handler_cls)
    print(
        f"[live_dashboard] Serving http://{args.host}:{args.port} (repo={REPO_ROOT})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
