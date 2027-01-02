"""Live localhost Mission Control HTTP server for StepCOVNet autoresearch.

Serves a repo-generic Precision Telemetry v2 UI backed by non-blocking local
and Colab telemetry caches (`GET /api/state` <20ms), live streaming log tail
(`GET /api/log`), on-demand per-song E2E diff (`GET /api/diff`), and manual
Colab re-probe (`POST /api/probe`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading
import time
from http import HTTPStatus
from http import server as http_server
from typing import Any
from urllib import parse as urllib_parse

from tools.campaign import (
    live_dashboard_colab,
    live_dashboard_data,
    live_dashboard_e2e,
    live_dashboard_local,
    live_dashboard_swarm,
    live_dashboard_ui,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
ASSETS_DIR = pathlib.Path(__file__).resolve().parent / "live_dashboard_assets"
_ASSET_CONTENT_TYPES: dict[str, str] = {
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".json": "application/json; charset=utf-8",
}


class TelemetryStore:
    """Background-refreshed telemetry store serving fast non-blocking snapshots.

    Attributes:
        repo_root: Active repository root directory.
        deadline_iso: Optional campaign deadline timestamp.
        swarm_dir_arg: Explicit swarm dir path, `"auto"`, or `"none"`.
    """

    def __init__(
        self,
        repo_root: pathlib.Path,
        *,
        deadline_iso: str = "",
        swarm_dir_arg: str = "auto",
        local_interval_sec: float = 4.0,
        colab_interval_sec: float = 45.0,
        enable_colab_probe: bool = True,
        start_threads: bool = True,
        brain_root: pathlib.Path | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.deadline_iso = deadline_iso
        self.swarm_dir_arg = swarm_dir_arg
        self._brain_root = brain_root
        self._local_interval = max(1.0, float(local_interval_sec))
        self._colab_interval = max(10.0, float(colab_interval_sec))
        self._enable_colab = enable_colab_probe
        self._stop_event = threading.Event()
        self._probe_event = threading.Event()
        self._lock = threading.Lock()
        self._hw_ring = live_dashboard_data.HardwareRingBuffer(maxlen=120)
        self._colab: dict[str, Any] = {
            "updated_utc": "",
            "status": "probing" if enable_colab_probe else "disabled",
            "cu_balance": None,
            "cu_rate": None,
            "cu_floor": live_dashboard_data.CU_RESERVE_FLOOR,
            "active_assignments": None,
            "sessions": [],
            "probe_lanes": [],
            "error": None,
        }
        self._cached_payload: dict[str, Any] = {}
        self.refresh_local_once()

        self._threads: list[threading.Thread] = []
        if start_threads:
            t_local = threading.Thread(target=self._local_loop, daemon=True)
            t_local.start()
            self._threads.append(t_local)
            if enable_colab_probe:
                t_colab = threading.Thread(target=self._colab_loop, daemon=True)
                t_colab.start()
                self._threads.append(t_colab)

    def refresh_local_once(self) -> dict[str, Any]:
        """Refresh local disk, git, GPU/RAM, and swarm telemetry synchronously.

        Returns:
            Freshly built `/api/state` payload dict.
        """
        swarm_dir = live_dashboard_swarm.discover_swarm_dir(
            self.repo_root, self.swarm_dir_arg, brain_root=self._brain_root
        )
        system = live_dashboard_data.collect_system_snapshot(self.repo_root)
        burn = live_dashboard_data.load_burn(self.repo_root)
        with self._lock:
            colab_copy = json.loads(json.dumps(self._colab))
        self._hw_ring.push(
            system=system,
            cu_balance=colab_copy.get("cu_balance"),
            eq_per_hr=burn.get("eq_per_hr"),
        )
        payload = live_dashboard_data.build_state_payload(
            self.repo_root,
            deadline_iso=self.deadline_iso,
            swarm_dir=swarm_dir,
            colab=colab_copy,
            system=system,
            hw_history=self._hw_ring.snapshot(),
        )
        with self._lock:
            self._cached_payload = payload
        return payload

    def refresh_colab_once(self) -> dict[str, Any]:
        """Run one Colab probe cycle and update cached Colab state.

        Returns:
            Colab snapshot dict.
        """
        snap = live_dashboard_colab.probe_colab_sessions(self.repo_root)
        with self._lock:
            self._colab = snap
        self.refresh_local_once()
        return snap

    def _local_loop(self) -> None:
        """Background loop refreshing local telemetry until stopped."""
        while not self._stop_event.wait(self._local_interval):
            try:
                self.refresh_local_once()
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write(f"[live_dashboard] local loop error: {exc}\n")

    def _colab_loop(self) -> None:
        """Background loop probing Colab sessions on schedule or manual trigger."""
        while not self._stop_event.is_set():
            self._probe_event.clear()
            try:
                self.refresh_colab_once()
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write(f"[live_dashboard] colab loop error: {exc}\n")
            if self._stop_event.is_set():
                break
            self._probe_event.wait(timeout=self._colab_interval)

    def trigger_probe(self) -> None:
        """Wake the Colab poller thread to run an immediate non-blocking re-probe."""
        self._probe_event.set()

    def stop(self) -> None:
        """Signal background threads to exit cleanly."""
        self._stop_event.set()
        self._probe_event.set()

    def state_snapshot(self) -> dict[str, Any]:
        """Return the latest precomputed `/api/state` payload in O(1) time."""
        with self._lock:
            return dict(self._cached_payload)

    def get_run_log(self, run_id: str, lines: int = 120) -> dict[str, Any] | None:
        """Return trailing log lines for either a local disk run or a remote Colab run.

        Args:
            run_id: Scoped run identifier (`tmp:foo`, `runs:bar`, `colab:baz`,
                or `remote:<sess>:<run>`).
            lines: Number of trailing lines to return.

        Returns:
            Dict with `id`, `source`, `lines`, and `updated_ts`, or `None`.
        """
        clamped = max(1, min(500, int(lines)))
        if run_id.startswith("remote:"):
            with self._lock:
                sessions = list(self._colab.get("sessions") or [])
            for sess in sessions:
                for run in sess.get("runs") or []:
                    if run.get("id") == run_id:
                        tail = list(run.get("raw_tail") or [])[-clamped:]
                        return {
                            "id": run_id,
                            "source": run.get("source", "Colab"),
                            "lines": tail,
                            "updated_ts": round(time.time(), 2),
                        }
            return None

        log_path = live_dashboard_local.resolve_run_log_path(self.repo_root, run_id)
        if log_path is None:
            return None
        return {
            "id": run_id,
            "source": str(log_path.relative_to(self.repo_root)),
            "lines": live_dashboard_local.tail_log_lines(log_path, lines=clamped),
            "updated_ts": round(time.time(), 2),
        }


def make_handler(
    store: TelemetryStore,
    *,
    assets_dir: pathlib.Path = ASSETS_DIR,
) -> type[http_server.BaseHTTPRequestHandler]:
    """Build an HTTP request handler bound to ``store`` and ``assets_dir``.

    Args:
        store: Live `TelemetryStore` instance.
        assets_dir: Directory containing static frontend assets.

    Returns:
        `BaseHTTPRequestHandler` subclass.
    """

    class DashboardHandler(http_server.BaseHTTPRequestHandler):
        """HTTP handler serving the Precision Telemetry v2 UI and JSON APIs."""

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            """Suppress default stderr request logging."""
            return

        def _send_bytes(self, status: HTTPStatus, body: bytes, ctype: str) -> None:
            """Write an HTTP response with `Cache-Control: no-store`."""
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: HTTPStatus, obj: Any) -> None:
            """Serialize ``obj`` as UTF-8 JSON and send response."""
            body = json.dumps(obj).encode("utf-8")
            self._send_bytes(status, body, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            """Handle `GET` requests for HTML shell, static assets, and JSON APIs."""
            parsed = urllib_parse.urlsplit(self.path)
            path = parsed.path
            qs = urllib_parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                html = live_dashboard_ui.render_dashboard_html(
                    assets_dir=assets_dir, inline=False
                )
                self._send_bytes(
                    HTTPStatus.OK, html.encode("utf-8"), "text/html; charset=utf-8"
                )
                return

            if path.startswith("/assets/"):
                rel = urllib_parse.unquote(path[len("/assets/") :])
                if not rel or "/" in rel or "\\" in rel or ".." in rel or "\x00" in rel:
                    self._send_bytes(
                        HTTPStatus.FORBIDDEN, b"Forbidden", "text/plain; charset=utf-8"
                    )
                    return
                try:
                    assets_root = assets_dir.resolve()
                    entry = next(
                        (item for item in assets_root.iterdir() if item.name == rel),
                        None,
                    )
                    if entry is None:
                        self._send_bytes(
                            HTTPStatus.NOT_FOUND,
                            b"Asset not found",
                            "text/plain; charset=utf-8",
                        )
                        return
                    asset = entry.resolve()
                    if not asset.is_relative_to(assets_root):
                        self._send_bytes(
                            HTTPStatus.FORBIDDEN,
                            b"Forbidden",
                            "text/plain; charset=utf-8",
                        )
                        return
                except (ValueError, OSError):
                    self._send_bytes(
                        HTTPStatus.FORBIDDEN, b"Forbidden", "text/plain; charset=utf-8"
                    )
                    return
                if not asset.is_file():
                    self._send_bytes(
                        HTTPStatus.NOT_FOUND,
                        b"Asset not found",
                        "text/plain; charset=utf-8",
                    )
                    return
                ctype = _ASSET_CONTENT_TYPES.get(
                    asset.suffix.lower(), "application/octet-stream"
                )
                self._send_bytes(HTTPStatus.OK, asset.read_bytes(), ctype)
                return

            if path == "/api/state":
                self._send_json(HTTPStatus.OK, store.state_snapshot())
                return

            if path == "/api/log":
                run_id = (qs.get("id") or [""])[0]
                lines_raw = (qs.get("lines") or ["120"])[0]
                lines_n = int(lines_raw) if lines_raw.isdigit() else 120
                result = store.get_run_log(run_id, lines=lines_n)
                if result is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND, {"error": f"Log not found: {run_id}"}
                    )
                    return
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/diff":
                base_id = (qs.get("base") or [""])[0]
                cand_id = (qs.get("cand") or [""])[0]
                diff = live_dashboard_e2e.compute_e2e_diff(
                    store.repo_root, base_id, cand_id
                )
                if diff is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": "Unable to compute diff for requested reports"},
                    )
                    return
                self._send_json(HTTPStatus.OK, diff)
                return

            self._send_bytes(
                HTTPStatus.NOT_FOUND, b"Not Found", "text/plain; charset=utf-8"
            )

        def do_POST(self) -> None:
            """Handle `POST /api/probe` to trigger immediate Colab re-probing."""
            path = urllib_parse.urlsplit(self.path).path
            if path == "/api/probe":
                store.trigger_probe()
                self._send_json(HTTPStatus.ACCEPTED, {"status": "probing"})
                return
            self._send_bytes(
                HTTPStatus.NOT_FOUND, b"Not Found", "text/plain; charset=utf-8"
            )

    return DashboardHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run StepCOVNet Precision Telemetry v2 live dashboard."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument(
        "--swarm-dir",
        default="auto",
        help="Path to swarm dir, 'auto' (newest matching brain), or 'none'.",
    )
    parser.add_argument("--deadline", default=live_dashboard_data.DEFAULT_DEADLINE_ISO)
    parser.add_argument("--probe-interval", type=float, default=45.0)
    parser.add_argument("--local-interval", type=float, default=4.0)
    parser.add_argument("--no-colab-probe", action="store_true")
    args = parser.parse_args(argv)

    repo_root = pathlib.Path(args.repo_root).expanduser().resolve()
    store = TelemetryStore(
        repo_root,
        deadline_iso=args.deadline,
        swarm_dir_arg=args.swarm_dir,
        local_interval_sec=args.local_interval,
        colab_interval_sec=args.probe_interval,
        enable_colab_probe=not args.no_colab_probe,
        start_threads=True,
    )
    handler_cls = make_handler(store)
    server = http_server.ThreadingHTTPServer((args.host, int(args.port)), handler_cls)
    print(
        f"[live_dashboard] Serving http://{args.host}:{args.port} "
        f"(repo={repo_root}, swarm={args.swarm_dir})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        store.stop()
        for th in store._threads:
            th.join(timeout=2.0)
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
