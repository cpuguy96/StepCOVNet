"""HTML/CSS frontend shell for the StepCOVNet live localhost dashboard."""

from __future__ import annotations

from tools.campaign.live_dashboard_js import DASHBOARD_JS

_DASHBOARD_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>StepCOVNet — Live Campaign Dashboard</title>
  <style>
    :root {
      --bg: #0b0f17;
      --card: #121826;
      --card-2: #172033;
      --border: #24324a;
      --fg: #edf2fa;
      --muted: #8fa1bc;
      --accent: #6366f1;
      --ood: #10b981;
      --id: #60a5fa;
      --warn: #f59e0b;
      --danger: #ef4444;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; padding: 18px 22px 40px;
      background: var(--bg); color: var(--fg);
      font-family: var(--sans); line-height: 1.45;
      -webkit-font-smoothing: antialiased;
    }
    .wrap { max-width: 1260px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }
    .hdr {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
      padding-bottom: 12px; border-bottom: 1px solid var(--border);
    }
    .title { font-size: 19px; font-weight: 700; letter-spacing: -0.01em; margin: 0; }
    .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 12px; }
    .pill {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border);
      background: var(--card); color: var(--fg); font-family: var(--mono); font-size: 11px;
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--ood); box-shadow: 0 0 8px var(--ood); animation: pulse 2s infinite; }
    @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
    button {
      background: var(--card-2); color: var(--fg); border: 1px solid var(--border);
      border-radius: 7px; padding: 5px 11px; font-size: 12px; cursor: pointer; font-weight: 500;
    }
    button:hover { border-color: var(--accent); }
    button.active { background: var(--accent); border-color: var(--accent); color: #fff; }
    .grid4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; }
    .grid3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }
    .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px 28px; }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 10px; padding: 15px 17px;
    }
    .kpi-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .kpi-lbl { font-size: 11.5px; font-weight: 600; color: var(--muted); }
    .kpi-val { font-family: var(--mono); font-size: 20px; font-weight: 700; margin-top: 6px; font-variant-numeric: tabular-nums; }
    .kpi-delta { font-family: var(--mono); font-size: 12px; margin-top: 4px; color: var(--ood); font-weight: 600; }
    .kpi-delta.warn { color: var(--warn); }
    .sec-hdr {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
      margin-bottom: 12px;
    }
    .sec-title { font-size: 12.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin: 0; }
    .btn-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
    .badge {
      display: inline-flex; align-items: center; gap: 4px;
      font-family: var(--mono); font-size: 10.5px; font-weight: 700; padding: 2px 7px; border-radius: 5px;
      white-space: nowrap;
    }
    .b-up { background: rgba(16,185,129,0.14); color: #34d399; border: 1px solid rgba(16,185,129,0.28); }
    .b-down { background: rgba(96,165,250,0.14); color: #93c5fd; border: 1px solid rgba(96,165,250,0.28); }
    .b-run { background: rgba(16,185,129,0.16); color: var(--ood); }
    .b-stale { background: rgba(239,68,68,0.18); color: var(--danger); }
    .b-done { background: rgba(96,165,250,0.18); color: var(--id); }
    .b-idle { background: rgba(138,155,181,0.16); color: var(--muted); }
    .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
    .lane-card {
      background: var(--card-2); border: 1px solid var(--border); border-radius: 8px; padding: 11px 13px;
      display: flex; flex-direction: column; gap: 6px;
    }
    .lane-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
    .lane-title { font-size: 13px; font-weight: 600; color: var(--fg); word-break: break-word; }
    .lane-meta { font-family: var(--mono); font-size: 11.5px; color: var(--muted); word-break: break-word; }
    .ms-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 10px; }
    .ms-card {
      background: var(--card-2); border: 1px solid var(--border); border-left: 3px solid var(--ood);
      border-radius: 8px; padding: 9px 11px; display: flex; flex-direction: column; gap: 4px;
    }
    .ms-card.id { border-left-color: var(--id); }
    .ms-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
    .ms-time { font-family: var(--mono); font-size: 10.5px; color: var(--muted); }
    .ms-title { font-size: 12.5px; font-weight: 600; color: var(--fg); }
    .ms-gain { font-family: var(--mono); font-size: 11.5px; color: var(--ood); font-weight: 600; }
    .bar-row { display: flex; flex-direction: column; gap: 6px; }
    .bar-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
    .bar-name { display: inline-flex; align-items: center; gap: 7px; font-size: 13px; font-weight: 500; }
    .bar-vals { font-family: var(--mono); font-size: 12px; display: inline-flex; align-items: baseline; gap: 6px; }
    .track { position: relative; height: 11px; border-radius: 6px; background: #1c263b; overflow: hidden; }
    .bar-base { position: absolute; left: 0; top: 0; bottom: 0; background: #3b4b6b; border-radius: 6px 0 0 6px; }
    .bar-gain { position: absolute; top: 0; bottom: 0; border-radius: 0 6px 6px 0; transition: all 0.35s ease; }
    .bar-now-line { position: absolute; top: 0; bottom: 0; width: 2px; background: #fff; }
    .bar-axis { display: flex; justify-content: space-between; font-family: var(--mono); font-size: 10px; color: var(--muted); }
    .pos { color: #34d399; font-weight: 700; }
    .neg { color: #f87171; font-weight: 700; }
    .legend { display: flex; gap: 14px; font-size: 11.5px; color: var(--muted); align-items: center; flex-wrap: wrap; }
    .swatch { width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 5px; }
    .tooltip { font-family: var(--mono); font-size: 11.5px; color: var(--fg); background: var(--card-2); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; margin-top: 8px; }
    .tbl-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; font-family: var(--mono); font-variant-numeric: tabular-nums; }
    th, td { text-align: right; padding: 8px 9px; border-bottom: 1px solid #1d283d; }
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2), th:nth-child(3), td:nth-child(3) { text-align: left; }
    td:nth-child(3) { font-family: var(--sans); font-weight: 500; white-space: normal; min-width: 190px; }
    th { color: var(--muted); font-weight: 600; font-size: 11px; white-space: nowrap; }
    tr:hover td { background: rgba(99,102,241,0.08); }
  </style>
</head>
<body>
  <div class="wrap">
    <header class="hdr">
      <h1 class="title">StepCOVNet Live Dashboard</h1>
      <div class="controls">
        <span class="pill"><span class="dot" id="liveDot"></span><span id="liveStatus">LIVE · 15s</span></span>
        <span class="pill" id="countdown">Runway: --</span>
        <span class="pill" id="updatedAt">--</span>
        <button id="toggleAuto" class="active">Auto: ON</button>
        <button id="refreshBtn">Refresh</button>
      </div>
    </header>

    <section class="grid4" id="heroKpis"></section>

    <section class="card">
      <div class="sec-hdr">
        <h2 class="sec-title">Progress Over Time</h2>
        <div class="btn-row" id="scaleModeBtns"></div>
      </div>
      <div class="btn-row" style="margin-bottom:10px" id="chartMetricBtns"></div>
      <div class="legend" style="margin-bottom:8px">
        <span><span class="swatch" style="background:var(--ood)"></span>Unseen Songs (OOD)</span>
        <span><span class="swatch" style="background:var(--id)"></span>Validation Songs (ID)</span>
        <span id="chartDirBadge" class="badge b-up">↑ Higher is better</span>
        <span id="scaleBadge" class="badge b-run">True 0–100% Scale</span>
      </div>
      <div id="trendChart"></div>
      <div class="tooltip" id="chartTooltip">Hover any dot to inspect that wave's exact time, title, and scores.</div>
    </section>

    <section class="card">
      <div class="sec-hdr">
        <h2 class="sec-title">What Improved &amp; When (Breakthrough Milestones)</h2>
        <div class="btn-row" id="msFilterBtns"></div>
      </div>
      <div class="ms-grid" id="milestonesGrid"></div>
    </section>

    <section class="card">
      <div class="sec-hdr">
        <div>
          <h2 class="sec-title">Baseline → Now (All Metrics · True Zero-Based Bars)</h2>
          <div class="legend" style="margin-top:5px">
            <span><span class="swatch" style="background:#3b4b6b"></span>Baseline</span>
            <span><span class="swatch" style="background:#10b981"></span>Improvement</span>
            <span><span class="swatch" style="background:#ef4444"></span>Regression</span>
            <span class="badge b-up">↑ Higher better</span>
            <span class="badge b-down">↓ Lower better</span>
          </div>
        </div>
        <div class="btn-row" id="groupFilterBtns"></div>
      </div>
      <div id="metricsSections" style="display:flex;flex-direction:column;gap:20px"></div>
    </section>

    <section class="card">
      <div class="sec-hdr">
        <h2 class="sec-title">Live Training Lanes</h2>
        <span class="mono" style="font-size:11px;color:var(--muted)" id="lanesMeta">Probing...</span>
      </div>
      <div class="grid3" id="lanesGrid"></div>
    </section>

    <section class="card">
      <div class="sec-hdr">
        <h2 class="sec-title">All Completed Waves</h2>
        <div class="btn-row" id="tableFilterBtns"></div>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead>
            <tr>
              <th>Suite</th><th>Time</th><th>Wave / Change</th>
              <th>E2E ↑</th><th>Timing@20ms ↑</th><th>Note Kind ↑</th>
              <th>Hold F1 ↑</th><th>Jump F1 ↑</th><th>K4 Arrow ↑</th>
              <th>Density ↑</th><th>Speed ↓</th><th>Checks</th>
            </tr>
          </thead>
          <tbody id="runsBody"></tbody>
        </table>
      </div>
    </section>
  </div>
  <script>"""

_DASHBOARD_TAIL = """  </script>
</body>
</html>
"""


def render_dashboard_html() -> str:
    """Return self-contained live dashboard HTML (polls ``/api/state`` every 15s)."""
    return _DASHBOARD_HEAD + DASHBOARD_JS + _DASHBOARD_TAIL
