"""Client-side JavaScript renderer for the StepCOVNet live dashboard."""

from __future__ import annotations

DASHBOARD_JS = """
    const CHART_METRICS = [
      { key: "e2e_score", label: "Overall E2E", fmt: v => v.toFixed(4), invert: false, max: 1.0 },
      { key: "matched_hold_f1", label: "Hold F1", fmt: v => (v*100).toFixed(1)+"%", invert: false, max: 1.0 },
      { key: "matched_jump_f1", label: "Jump F1", fmt: v => (v*100).toFixed(1)+"%", invert: false, max: 1.0 },
      { key: "matched_note_kind_acc", label: "Note Kind Acc", fmt: v => (v*100).toFixed(1)+"%", invert: false, max: 1.0 },
      { key: "ev_f1_20ms", label: "Timing F1@20ms", fmt: v => (v*100).toFixed(1)+"%", invert: false, max: 1.0 },
      { key: "matched_k4_arrow_acc", label: "K4 Arrow Acc", fmt: v => (v*100).toFixed(1)+"%", invert: false, max: 1.0 },
      { key: "density_cal", label: "Density Match", fmt: v => (v*100).toFixed(1)+"%", invert: false, max: 1.0 },
      { key: "sec_per_chart", label: "Decode Time (s)", fmt: v => v.toFixed(2)+"s", invert: true, max: 3.5 },
    ];

    const METRIC_SPECS_OOD = [
      { key: "e2e_score", name: "Overall E2E Score", min: 0.0, max: 1.0, unit: "score" },
      { key: "ev_f1_20ms", name: "Timing F1 @ 20ms", min: 0.0, max: 1.0, unit: "pct" },
      { key: "ev_f1_50ms", name: "Timing F1 @ 50ms", min: 0.0, max: 1.0, unit: "pct" },
      { key: "matched_note_kind_acc", name: "Note Kind Accuracy", min: 0.0, max: 1.0, unit: "pct" },
      { key: "matched_hold_f1", name: "Hold F1", min: 0.0, max: 1.0, unit: "pct" },
      { key: "matched_jump_f1", name: "Jump F1", min: 0.0, max: 1.0, unit: "pct" },
      { key: "matched_k4_arrow_acc", name: "K4 Arrow Pattern Acc", min: 0.0, max: 1.0, unit: "pct" },
      { key: "density_cal", name: "Density Calibration", min: 0.0, max: 1.0, unit: "pct" },
      { key: "style_match", name: "Style Match", min: 0.0, max: 1.0, unit: "pct" },
      { key: "arrow_dist_match", name: "Arrow Distribution Match", min: 0.0, max: 1.0, unit: "pct" },
    ];

    const METRIC_SPECS_ID = [
      { key: "e2e_score", name: "Overall E2E Score", min: 0.0, max: 1.0, unit: "score" },
      { key: "ev_f1_20ms", name: "Timing F1 @ 20ms", min: 0.0, max: 1.0, unit: "pct" },
      { key: "ev_f1_50ms", name: "Timing F1 @ 50ms", min: 0.0, max: 1.0, unit: "pct" },
      { key: "matched_note_kind_acc", name: "Note Kind Accuracy", min: 0.0, max: 1.0, unit: "pct" },
      { key: "matched_hold_f1", name: "Hold F1", min: 0.0, max: 1.0, unit: "pct" },
      { key: "matched_jump_f1", name: "Jump F1", min: 0.0, max: 1.0, unit: "pct" },
      { key: "matched_k4_arrow_acc", name: "K4 Arrow Pattern Acc", min: 0.0, max: 1.0, unit: "pct" },
      { key: "density_cal", name: "Density Calibration", min: 0.0, max: 1.0, unit: "pct" },
      { key: "style_match", name: "Style Match", min: 0.0, max: 1.0, unit: "pct" },
      { key: "sec_per_chart", name: "Decode Time / Chart", min: 0.0, max: 3.5, unit: "sec", invert: true },
    ];

    let state = null;
    let activeChartMetric = "e2e_score";
    let chartScaleMode = "honest";
    let activeMs = "OOD";
    let activeGroup = "all";
    let activeTable = "all";
    let autoOn = true;
    let timer = null;

    function getTs(r) {
      if (r.started_utc) {
        const parsed = Date.parse(r.started_utc);
        if (Number.isFinite(parsed)) return parsed;
      }
      return (r.mtime || 0) * 1000;
    }

    function fmtShortTime(ts) {
      const d = new Date(ts);
      const mon = d.toLocaleString("en-US", { month: "short" });
      return `${mon} ${d.getDate()} · ${String(d.getHours()).padStart(2,"0")}:${String(d.getMinutes()).padStart(2,"0")}`;
    }

    function fmtVal(v, unit) {
      if (v == null || Number.isNaN(v)) return "--";
      if (unit === "score") return v.toFixed(4);
      if (unit === "nll5") return v.toFixed(5);
      if (unit === "pct") return (v * 100).toFixed(2) + "%";
      if (unit === "sec") return v.toFixed(2) + "s";
      if (unit === "meq") return v.toFixed(2) + "M/h";
      return String(v);
    }

    function fmtDelta(base, now, unit, invert) {
      const d = now - base;
      const good = invert ? d <= 0 : d >= 0;
      const arrow = d === 0 ? "" : (good ? "▲ " : "▼ ");
      const sign = d >= 0 ? "+" : "";
      let txt = "";
      if (unit === "score") txt = sign + Math.round(d * 10000) + " bps";
      else if (unit === "nll5") txt = sign + (d * 10000).toFixed(1) + " bps";
      else if (unit === "pct") txt = sign + (d * 100).toFixed(2) + " pp";
      else if (unit === "sec") txt = sign + d.toFixed(2) + "s";
      else if (unit === "meq") txt = sign + d.toFixed(2) + "M/h";
      else txt = sign + d.toFixed(3);
      return { txt: arrow + txt, cls: good ? "pos" : "neg", good };
    }

    function dirBadge(invert) {
      return invert
        ? `<span class="badge b-down">↓ Lower</span>`
        : `<span class="badge b-up">↑ Higher</span>`;
    }

    function renderHero() {
      const ob = state.ood_baseline, ol = state.ood_latest;
      const ib = state.id_baseline, il = state.id_latest;
      const burn = state.burn || {};
      const oodBps = (ob && ol) ? Math.round((ol.e2e_score - ob.e2e_score) * 10000) : 0;
      const idBps = (ib && il) ? Math.round((il.e2e_score - ib.e2e_score) * 10000) : 0;
      const holdIdPp = (ib && il) ? ((il.matched_hold_f1 - ib.matched_hold_f1) * 100).toFixed(2) : "--";
      const holdOodPp = (ob && ol) ? ((ol.matched_hold_f1 - ob.matched_hold_f1) * 100).toFixed(2) : "--";
      const eqM = ((burn.eq_per_hr || 0) / 1e6).toFixed(2);
      const cache = (burn.cache_hit_pct || 0).toFixed(1);

      document.getElementById("heroKpis").innerHTML = `
        <div class="card">
          <div class="kpi-top"><span class="kpi-lbl">Unseen Songs E2E (OOD)</span>${dirBadge(false)}</div>
          <div class="kpi-val">${ob ? ob.e2e_score.toFixed(4) : "--"} → ${ol ? ol.e2e_score.toFixed(4) : "--"}</div>
          <div class="kpi-delta">▲ +${oodBps} bps · ${ol ? ol.title : "--"}</div>
        </div>
        <div class="card">
          <div class="kpi-top"><span class="kpi-lbl">Validation Songs E2E (ID)</span>${dirBadge(false)}</div>
          <div class="kpi-val">${ib ? ib.e2e_score.toFixed(4) : "--"} → ${il ? il.e2e_score.toFixed(4) : "--"}</div>
          <div class="kpi-delta">▲ +${idBps} bps · ${il && il.guardrails_pass ? "All 9 checks PASS" : "Check"}</div>
        </div>
        <div class="card">
          <div class="kpi-top"><span class="kpi-lbl">Hold F1 (ID / Unseen OOD)</span>${dirBadge(false)}</div>
          <div class="kpi-val">${il ? (il.matched_hold_f1*100).toFixed(1) : "--"}% / ${ol ? (ol.matched_hold_f1*100).toFixed(1) : "--"}%</div>
          <div class="kpi-delta">▲ +${holdIdPp} / +${holdOodPp} pp vs baseline</div>
        </div>
        <div class="card">
          <div class="kpi-top"><span class="kpi-lbl">Swarm Token Burn</span>${dirBadge(true)}</div>
          <div class="kpi-val">${eqM}M eq/h</div>
          <div class="kpi-delta">Cache hit ${cache}% (down from 13.3M/h)</div>
        </div>
      `;
    }

    function renderChart() {
      const m = CHART_METRICS.find(x => x.key === activeChartMetric) || CHART_METRICS[0];
      document.getElementById("chartMetricBtns").innerHTML = CHART_METRICS.map(x =>
        `<button class="${x.key === activeChartMetric ? "active" : ""}" onclick="setChartMetric('${x.key}')">${x.label} ${x.invert ? "↓" : "↑"}</button>`
      ).join("");
      document.getElementById("scaleModeBtns").innerHTML = [
        ["honest", "True Zero-Based Scale"],
        ["zoomed", "Zoomed Δ-View"],
      ].map(([k, l]) =>
        `<button class="${chartScaleMode === k ? "active" : ""}" onclick="setScaleMode('${k}')">${l}</button>`
      ).join("");

      const dirEl = document.getElementById("chartDirBadge");
      dirEl.className = "badge " + (m.invert ? "b-down" : "b-up");
      dirEl.textContent = m.invert ? "↓ Lower is better" : "↑ Higher is better";

      const badge = document.getElementById("scaleBadge");
      const idPts = (state.id_runs || []).map(r => ({ ts: getTs(r), y: r[m.key], r, suite: "ID" }));
      const oodPts = (state.ood_runs || []).map(r => ({ ts: getTs(r), y: r[m.key], r, suite: "OOD" }));
      const allPts = [...idPts, ...oodPts];
      const allY = allPts.map(p => p.y).filter(v => Number.isFinite(v));
      if (!allY.length) return;

      const allTs = allPts.map(p => p.ts).filter(v => Number.isFinite(v));
      const minTs = Math.min(...allTs), maxTs = Math.max(...allTs);
      const spanTs = Math.max(1, maxTs - minTs);

      let lo, hi;
      if (chartScaleMode === "honest") {
        lo = 0.0;
        hi = Math.max(m.max, Math.max(...allY) * 1.05);
        badge.className = "badge b-run";
        badge.textContent = m.invert ? `True 0–${hi.toFixed(1)}s Scale` : "True 0–100% Scale";
      } else {
        const minY = Math.min(...allY), maxY = Math.max(...allY);
        const padY = Math.max((maxY - minY) * 0.16, 0.002);
        lo = Math.max(0.0, minY - padY);
        hi = m.invert ? maxY + padY : Math.min(1.0, maxY + padY);
        badge.className = "badge b-stale";
        badge.textContent = "⚠ Zoomed Y-Axis (Not Zero-Based)";
      }

      const W = 1140, H = 285, ml = 62, mr = 64, mt = 24, mb = 40;
      const pw = W - ml - mr, ph = H - mt - mb;
      const xPos = ts => ml + ((ts - minTs) / spanTs) * pw;
      const yPos = v => mt + (1 - (v - lo) / (hi - lo)) * ph;

      let grid = "";
      for (let i = 0; i <= 5; i++) {
        const v = lo + ((hi - lo) * i) / 5;
        const y = yPos(v);
        grid += `<line x1="${ml}" y1="${y}" x2="${W-mr}" y2="${y}" stroke="#1f2b42" stroke-dasharray="3,3"/>`;
        grid += `<text x="${ml-8}" y="${y+4}" text-anchor="end" fill="#8fa1bc" font-size="11" font-family="var(--mono)">${m.fmt(v)}</text>`;
      }
      for (let i = 0; i <= 4; i++) {
        const ts = minTs + (spanTs * i) / 4;
        const x = xPos(ts);
        grid += `<line x1="${x.toFixed(1)}" y1="${mt}" x2="${x.toFixed(1)}" y2="${H-mb}" stroke="#172033"/>`;
        grid += `<text x="${x.toFixed(1)}" y="${H-12}" text-anchor="middle" fill="#8fa1bc" font-size="10.5" font-family="var(--mono)">${fmtShortTime(ts)}</text>`;
      }

      const oodMs = (state.milestones || []).filter(ms => ms.suite === "OOD");
      let lastLabelX = -999;
      oodMs.forEach(ms => {
        const x = xPos(getTs(ms));
        grid += `<line x1="${x.toFixed(1)}" y1="${mt}" x2="${x.toFixed(1)}" y2="${H-mb}" stroke="rgba(16,185,129,0.28)" stroke-dasharray="2,3"/>`;
        if (x - lastLabelX > 72) {
          grid += `<text x="${x.toFixed(1)}" y="${mt-7}" text-anchor="middle" fill="#34d399" font-size="10" font-weight="700" font-family="var(--mono)">${ms.label}</text>`;
          lastLabelX = x;
        }
      });

      const drawSeries = (pts, color, dyLbl) => {
        if (!pts.length) return "";
        const coords = pts.map(p => [xPos(p.ts), yPos(p.y), p]);
        const d = coords.map((c, i) => `${i === 0 ? "M" : "L"}${c[0].toFixed(1)},${c[1].toFixed(1)}`).join(" ");
        let out = `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.5" stroke-linejoin="round"/>`;
        coords.forEach(([cx, cy, p], i) => {
          const isLast = i === coords.length - 1;
          const tip = `${p.suite} · ${fmtShortTime(p.ts)} · ${p.r.title} · ${m.label}: ${m.fmt(p.y)} (E2E ${p.r.e2e_score.toFixed(4)}, Hold ${(p.r.matched_hold_f1*100).toFixed(1)}%, Kind ${(p.r.matched_note_kind_acc*100).toFixed(1)}%)`;
          out += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isLast ? 5.5 : 3.8}" fill="${color}" stroke="#0b0f17" stroke-width="1.5" style="cursor:pointer" onmouseenter="showTip('${tip.replace(/'/g,"")}')"/>`;
          if (isLast) {
            out += `<text x="${(cx+8).toFixed(1)}" y="${(cy+dyLbl).toFixed(1)}" fill="${color}" font-size="11.5" font-weight="700" font-family="var(--mono)">${m.fmt(p.y)}</text>`;
          }
        });
        return out;
      };

      document.getElementById("trendChart").innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block;height:auto">
          ${grid}
          ${drawSeries(idPts, "#60a5fa", -6)}
          ${drawSeries(oodPts, "#10b981", 12)}
        </svg>
      `;
    }

    function renderMilestones() {
      document.getElementById("msFilterBtns").innerHTML = [
        ["OOD", "Unseen OOD"],
        ["ID", "Validation ID"],
        ["ALL", "Both"],
      ].map(([k, l]) =>
        `<button class="${activeMs === k ? "active" : ""}" onclick="setMs('${k}')">${l}</button>`
      ).join("");

      const list = (state.milestones || []).filter(m => activeMs === "ALL" || m.suite === activeMs);
      document.getElementById("milestonesGrid").innerHTML = list.map(m => `
        <div class="ms-card ${m.suite === "ID" ? "id" : ""}">
          <div class="ms-top">
            <span class="badge ${m.suite === "OOD" ? "b-run" : "b-done"}">${m.suite}</span>
            <span class="ms-time">${fmtShortTime(getTs(m))}</span>
          </div>
          <div class="ms-title">${m.title}</div>
          <div class="ms-gain">${m.reason}</div>
          <div class="ms-time">E2E ${m.e2e_score.toFixed(4)} · Hold ${(m.matched_hold_f1*100).toFixed(1)}% · Kind ${(m.matched_note_kind_acc*100).toFixed(1)}%</div>
        </div>
      `).join("");
    }

    function renderMetrics() {
      const filters = [
        ["all", "All"],
        ["ood", "Unseen OOD (10)"],
        ["id", "Validation ID (10)"],
        ["hw", "Upstream & Speed (7)"],
      ];
      document.getElementById("groupFilterBtns").innerHTML = filters.map(([k, l]) =>
        `<button class="${activeGroup === k ? "active" : ""}" onclick="setGroup('${k}')">${l}</button>`
      ).join("");

      const groups = [];
      if (state.ood_baseline && state.ood_latest) {
        groups.push({
          id: "ood",
          title: `Unseen Songs (OOD) · ${state.ood_baseline.title} → ${state.ood_latest.title}`,
          rows: METRIC_SPECS_OOD.map(s => ({
            name: s.name, base: state.ood_baseline[s.key], now: state.ood_latest[s.key],
            min: s.min, max: s.max, unit: s.unit, invert: !!s.invert,
          })),
        });
      }
      if (state.id_baseline && state.id_latest) {
        groups.push({
          id: "id",
          title: `Validation Songs (ID) · ${state.id_baseline.title} → ${state.id_latest.title}`,
          rows: METRIC_SPECS_ID.map(s => ({
            name: s.name, base: state.id_baseline[s.key], now: state.id_latest[s.key],
            min: s.min, max: s.max, unit: s.unit, invert: !!s.invert,
          })),
        });
      }
      groups.push({
        id: "hw",
        title: "Upstream Models, Training Speed & Swarm Efficiency",
        rows: state.upstream_and_hw || [],
      });

      const vis = activeGroup === "all" ? groups : groups.filter(g => g.id === activeGroup);
      document.getElementById("metricsSections").innerHTML = vis.map(g => `
        <div>
          <div style="font-size:12px;color:var(--muted);margin-bottom:12px;font-weight:600">${g.title}</div>
          <div class="grid2">
            ${g.rows.map(r => {
              const pct = v => Math.max(0, Math.min(100, ((v - r.min) / (r.max - r.min)) * 100));
              const pBase = pct(r.base), pNow = pct(r.now);
              const d = fmtDelta(r.base, r.now, r.unit, r.invert);
              const segLeft = Math.min(pBase, pNow);
              const segWidth = Math.max(0.8, Math.abs(pNow - pBase));
              const segColor = d.good ? "#10b981" : "#ef4444";
              return `
                <div class="bar-row">
                  <div class="bar-head">
                    <span class="bar-name">${r.name} ${dirBadge(r.invert)}</span>
                    <span class="bar-vals">
                      <span style="color:var(--muted)">${fmtVal(r.base, r.unit)}</span>
                      <span>→</span>
                      <strong>${fmtVal(r.now, r.unit)}</strong>
                      <span class="${d.cls}">${d.txt}</span>
                    </span>
                  </div>
                  <div class="track">
                    <div class="bar-base" style="width:${Math.min(pBase, pNow).toFixed(1)}%"></div>
                    <div class="bar-gain" style="left:${segLeft.toFixed(1)}%;width:${segWidth.toFixed(1)}%;background:${segColor}"></div>
                    <div class="bar-now-line" style="left:${pNow.toFixed(1)}%"></div>
                  </div>
                  <div class="bar-axis">
                    <span>${fmtVal(r.min, r.unit)}</span>
                    <span>${fmtVal(r.max, r.unit)}</span>
                  </div>
                </div>
              `;
            }).join("")}
          </div>
        </div>
      `).join("");
    }

    function renderLanes() {
      const lanes = state.lanes || [];
      document.getElementById("lanesMeta").textContent = state.lanes_updated_utc
        ? `Checked ${fmtShortTime(Date.parse(state.lanes_updated_utc))}`
        : "Probing...";
      if (!lanes.length) {
        document.getElementById("lanesGrid").innerHTML = `<div class="lane-card"><span class="lane-meta">Probing L4 / T4 / TPU...</span></div>`;
        return;
      }
      document.getElementById("lanesGrid").innerHTML = lanes.map(l => {
        const cls = l.status === "running" ? "b-run" : (l.status === "stale" ? "b-stale" : (l.status === "done" ? "b-done" : "b-idle"));
        const epStr = l.eps_total ? `ep ${l.eps_done}/${l.eps_total}` : `ep ${l.eps_done}`;
        const ageStr = l.age_sec != null ? `· ${l.age_sec}s ago` : "";
        return `
          <div class="lane-card">
            <div class="lane-top">
              <strong class="mono">${l.tier}</strong>
              <span class="badge ${cls}">${l.status} · ${epStr} ${ageStr}</span>
            </div>
            <div class="lane-title">${l.title || l.run_name}</div>
            <div class="lane-meta">${l.summary || ""}</div>
          </div>
        `;
      }).join("");
    }

    function renderTable() {
      const filters = [["all", "All"], ["ood", "Unseen OOD"], ["id", "Validation ID"]];
      document.getElementById("tableFilterBtns").innerHTML = filters.map(([k, l]) =>
        `<button class="${activeTable === k ? "active" : ""}" onclick="setTable('${k}')">${l}</button>`
      ).join("");

      let rows = [];
      if (activeTable !== "id") {
        rows.push(...(state.ood_runs || []).map(r => ({ ...r, suite: "OOD" })));
        rows.push(...(state.extra_ood_runs || []).map(r => ({ ...r, suite: "OOD-2" })));
      }
      if (activeTable !== "ood") rows.push(...(state.id_runs || []).map(r => ({ ...r, suite: "ID" })));
      rows.sort((a, b) => getTs(b) - getTs(a));

      document.getElementById("runsBody").innerHTML = rows.slice(0, 30).map(r => `
        <tr>
          <td><span class="badge ${r.suite === "OOD" ? "b-run" : "b-done"}">${r.suite}</span></td>
          <td>${fmtShortTime(getTs(r))}</td>
          <td title="${r.name}">${r.title}</td>
          <td><strong>${r.e2e_score.toFixed(4)}</strong></td>
          <td>${(r.ev_f1_20ms*100).toFixed(2)}%</td>
          <td>${(r.matched_note_kind_acc*100).toFixed(2)}%</td>
          <td>${(r.matched_hold_f1*100).toFixed(2)}%</td>
          <td>${(r.matched_jump_f1*100).toFixed(2)}%</td>
          <td>${(r.matched_k4_arrow_acc*100).toFixed(2)}%</td>
          <td>${(r.density_cal*100).toFixed(2)}%</td>
          <td>${r.sec_per_chart.toFixed(2)}s</td>
          <td class="${r.guardrails_pass ? "pos" : "neg"}">${r.guardrails_pass ? "PASS" : "FAIL"}</td>
        </tr>
      `).join("");
    }

    function updateCountdown() {
      if (!state || !state.deadline_iso) return;
      const ms = new Date(state.deadline_iso).getTime() - Date.now();
      if (ms <= 0) {
        document.getElementById("countdown").textContent = "Deadline reached";
        return;
      }
      const h = Math.floor(ms / 3600000);
      const m = Math.floor((ms % 3600000) / 60000);
      const s = Math.floor((ms % 60000) / 1000);
      document.getElementById("countdown").textContent = `Runway: ${h}h ${String(m).padStart(2,"0")}m ${String(s).padStart(2,"0")}s`;
    }

    window.setChartMetric = k => { activeChartMetric = k; renderChart(); };
    window.setScaleMode = k => { chartScaleMode = k; renderChart(); };
    window.setMs = k => { activeMs = k; renderMilestones(); };
    window.setGroup = k => { activeGroup = k; renderMetrics(); };
    window.setTable = k => { activeTable = k; renderTable(); };
    window.showTip = txt => { document.getElementById("chartTooltip").textContent = txt; };

    async function fetchState() {
      try {
        const res = await fetch("/api/state", { cache: "no-store" });
        state = await res.json();
        document.getElementById("updatedAt").textContent = new Date().toLocaleTimeString();
        renderHero();
        renderChart();
        renderMilestones();
        renderMetrics();
        renderLanes();
        renderTable();
        updateCountdown();
      } catch (e) {
        document.getElementById("liveStatus").textContent = "RECONNECTING...";
      }
    }

    document.getElementById("refreshBtn").addEventListener("click", fetchState);
    document.getElementById("toggleAuto").addEventListener("click", () => {
      autoOn = !autoOn;
      const btn = document.getElementById("toggleAuto");
      btn.textContent = autoOn ? "Auto: ON" : "Auto: OFF";
      btn.classList.toggle("active", autoOn);
      document.getElementById("liveStatus").textContent = autoOn ? "LIVE · 15s" : "PAUSED";
      document.getElementById("liveDot").style.background = autoOn ? "var(--ood)" : "var(--muted)";
      if (timer) clearInterval(timer);
      if (autoOn) timer = setInterval(fetchState, 15000);
    });

    fetchState();
    timer = setInterval(fetchState, 15000);
    setInterval(updateCountdown, 1000);
"""
