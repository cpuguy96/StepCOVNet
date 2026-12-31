/* Zero-dependency Canvas & SVG telemetry renderers for StepCOVNet Mission Control v2 */
(function (global) {
  "use strict";

  const PALETTE = ["#38bdf8", "#10b981", "#f59e0b", "#c084fc"];
  const MIN_SPAN_FINE = 1 / 100000;
  const MIN_SPAN_COARSE = 1 / 10000;

  function esc(val) {
    return String(val == null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function cssVar(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }

  function setupCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.max(1, Math.min(2, global.devicePixelRatio || 1));
    const w = Math.max(260, Math.floor(rect.width));
    const h = Math.max(180, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function renderMiniSparklineSvg(points, overtrainFlag) {
    const vals = (points || []).map(p => p.val).filter(v => typeof v === "number" && Number.isFinite(v));
    if (vals.length < 2) {
      return '<span class="mono" style="font-size:10.5px;color:var(--muted)">no curve</span>';
    }
    const W = 112, H = 32, pad = 3;
    const minV = Math.min(...vals), maxV = Math.max(...vals);
    const span = Math.max(MIN_SPAN_FINE, maxV - minV);
    const bestIdx = vals.indexOf(minV);
    const coords = vals.map((v, i) => [
      pad + (i / (vals.length - 1)) * (W - pad * 2),
      pad + (1 - (v - minV) / span) * (H - pad * 2),
    ]);
    const pathD = coords.map((c, i) => `${i === 0 ? "M" : "L"}${c[0].toFixed(1)},${c[1].toFixed(1)}`).join(" ");
    let tailPath = "";
    if (overtrainFlag && bestIdx < coords.length - 1) {
      const tCoords = coords.slice(bestIdx);
      const tD = tCoords.map((c, i) => `${i === 0 ? "M" : "L"}${c[0].toFixed(1)},${c[1].toFixed(1)}`).join(" ");
      tailPath = `<path d="${tD}" fill="none" stroke="var(--bad)" stroke-width="2" stroke-linejoin="round"/>`;
    }
    const bx = coords[bestIdx][0].toFixed(1), by = coords[bestIdx][1].toFixed(1);
    return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">
      <path d="${pathD}" fill="none" stroke="var(--accent)" stroke-width="1.6" stroke-linejoin="round"/>
      ${tailPath}
      <circle cx="${bx}" cy="${by}" r="2.6" fill="var(--good)"/>
    </svg>`;
  }

  function renderHwSparklineSvg(samples, key, color, unit) {
    const vals = (samples || []).map(s => s[key]).filter(v => typeof v === "number" && Number.isFinite(v));
    if (vals.length < 2) {
      const single = vals.length === 1 ? `${vals[0]}${unit || ""}` : "--";
      return `<div class="mono" style="font-size:11px;color:var(--muted);height:36px;display:flex;align-items:center">${single} (sampling...)</div>`;
    }
    const W = 240, H = 38, pad = 3;
    const minV = Math.min(...vals), maxV = Math.max(...vals);
    const span = Math.max(MIN_SPAN_COARSE, maxV - minV);
    const coords = vals.map((v, i) => [
      pad + (i / (vals.length - 1)) * (W - pad * 2),
      pad + (1 - (v - minV) / span) * (H - pad * 2),
    ]);
    const lineD = coords.map((c, i) => `${i === 0 ? "M" : "L"}${c[0].toFixed(1)},${c[1].toFixed(1)}`).join(" ");
    const areaD = `${lineD} L${coords[coords.length - 1][0].toFixed(1)},${H - pad} L${coords[0][0].toFixed(1)},${H - pad} Z`;
    return `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" preserveAspectRatio="none">
      <path d="${areaD}" fill="${color}" fill-opacity="0.14"/>
      <path d="${lineD}" fill="none" stroke="${color}" stroke-width="1.75" stroke-linejoin="round"/>
    </svg>`;
  }

  function drawTrajectoryCanvas(canvas, tooltipEl, opts) {
    const { points, baselineScore, scaleMode, onPointClick } = opts;
    const { ctx, w, h } = setupCanvas(canvas);
    const fgMuted = cssVar("--muted", "#8b9bb4");
    const gridCol = cssVar("--grid-line", "rgba(148,163,184,0.12)");
    const accent = cssVar("--accent", "#38bdf8");
    const good = cssVar("--good", "#10b981");
    const bad = cssVar("--bad", "#ff3b5c");
    const surface = cssVar("--surface", "#0b0f17");

    if (!points || !points.length) {
      ctx.fillStyle = fgMuted;
      ctx.font = "12px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No General-ID E2E reports discovered yet (experiments/e2e/ or _tmp/e2e_*.json)", w / 2, h / 2);
      canvas._hitPoints = [];
      return;
    }

    const narrow = w < 460;
    const ml = narrow ? 48 : 56, mr = narrow ? 18 : 30, mt = 24, mb = 30;
    const pw = w - ml - mr, ph = h - mt - mb;
    const scores = points.map(p => p.e2e_score);
    if (typeof baselineScore === "number") scores.push(baselineScore);

    let lo = 0.0, hi = 1.0;
    if (scaleMode !== "honest") {
      const mn = Math.min(...scores), mx = Math.max(...scores);
      const pad = Math.max((mx - mn) * 0.22, 0.0025);
      lo = Math.max(0.0, mn - pad);
      hi = Math.min(1.0, mx + pad);
    }
    const spanY = Math.max(MIN_SPAN_FINE, hi - lo);
    const xAt = i => points.length === 1 ? ml + pw / 2 : ml + (i / (points.length - 1)) * pw;
    const yAt = v => mt + (1 - (v - lo) / spanY) * ph;

    // Grid
    ctx.strokeStyle = gridCol;
    ctx.lineWidth = 1;
    ctx.font = narrow ? "10px ui-monospace, monospace" : "10.5px ui-monospace, monospace";
    ctx.fillStyle = fgMuted;
    for (let i = 0; i <= 4; i++) {
      const v = lo + (spanY * i) / 4;
      const y = yAt(v);
      ctx.beginPath();
      ctx.moveTo(ml, y);
      ctx.lineTo(w - mr, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(v.toFixed(4), ml - 6, y + 3.5);
    }

    // Baseline dashed line + crisp left-aligned pill badge ABOVE line (zero dot collision)
    if (typeof baselineScore === "number") {
      const by = yAt(baselineScore);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = fgMuted;
      ctx.beginPath();
      ctx.moveTo(ml, by);
      ctx.lineTo(w - mr, by);
      ctx.stroke();
      ctx.restore();

      const pillTxt = `HEAD base ${baselineScore.toFixed(4)}`;
      ctx.font = "10px ui-monospace, monospace";
      const tw = ctx.measureText(pillTxt).width;
      const px = ml + 6;
      const py = Math.max(mt + 2, by - 19);
      ctx.fillStyle = surface;
      ctx.strokeStyle = cssVar("--border-strong", "#334155");
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(px, py, tw + 10, 15, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = fgMuted;
      ctx.textAlign = "left";
      ctx.fillText(pillTxt, px + 5, py + 11);
    }

    // Line & area
    const coords = points.map((p, i) => ({ x: xAt(i), y: yAt(p.e2e_score), p }));
    if (coords.length > 1) {
      ctx.beginPath();
      coords.forEach((c, i) => (i === 0 ? ctx.moveTo(c.x, c.y) : ctx.lineTo(c.x, c.y)));
      ctx.strokeStyle = accent;
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    // Points + non-overlapping X ticks (max 3 on narrow mobile, <=5 on desktop)
    const tickSet = new Set();
    if (coords.length <= 3) {
      coords.forEach((_, i) => tickSet.add(i));
    } else if (narrow) {
      tickSet.add(0);
      tickSet.add(Math.floor((coords.length - 1) / 2));
      tickSet.add(coords.length - 1);
    } else {
      const stepLbl = Math.max(1, Math.ceil((coords.length - 1) / 4));
      for (let i = 0; i < coords.length; i += stepLbl) tickSet.add(i);
      tickSet.add(coords.length - 1);
    }
    const maxChars = narrow ? 9 : 13;
    let lastTickRight = -999;
    coords.forEach((c, i) => {
      const col = c.p.guardrails_pass ? (c.p.delta_bps >= 0 ? good : accent) : bad;
      ctx.beginPath();
      ctx.arc(c.x, c.y, i === coords.length - 1 ? 5.2 : 4.2, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = surface;
      ctx.stroke();

      if (tickSet.has(i)) {
        ctx.font = narrow ? "9.5px ui-monospace, monospace" : "10.5px ui-monospace, monospace";
        ctx.fillStyle = fgMuted;
        const rawLbl = (c.p.run_name || c.p.label || "").replace(/^e2e_/i, "");
        const lbl = rawLbl.length > maxChars ? rawLbl.slice(0, maxChars - 1) + "…" : rawLbl;
        const tw = ctx.measureText(lbl).width;
        const clampedX = Math.max(ml + tw / 2, Math.min(w - mr - tw / 2, c.x));
        if (clampedX - tw / 2 > lastTickRight + 6) {
          ctx.textAlign = "center";
          ctx.fillText(lbl, clampedX, h - 10);
          lastTickRight = clampedX + tw / 2;
        }
      }
    });

    canvas._hitPoints = coords;
    canvas._onPointClick = onPointClick;

    if (!canvas._boundTrajEvents) {
      canvas._boundTrajEvents = true;
      canvas.addEventListener("mousemove", ev => {
        const hits = canvas._hitPoints || [];
        if (!hits.length) return;
        const r = canvas.getBoundingClientRect();
        const mx = ev.clientX - r.left, my = ev.clientY - r.top;
        let best = null, bestD = 26;
        hits.forEach(c => {
          const d = Math.hypot(c.x - mx, c.y - my);
          if (d < bestD) { bestD = d; best = c; }
        });
        if (!best) {
          tooltipEl.classList.add("hidden");
          return;
        }
        const p = best.p;
        const dStr = typeof p.delta_bps === "number" ? `${p.delta_bps >= 0 ? "+" : ""}${p.delta_bps.toFixed(1)} bps` : "--";
        tooltipEl.innerHTML = `<div style="font-weight:700">${esc(p.label)}</div>
          <div class="mono" style="margin-top:2px">E2E <strong>${p.e2e_score.toFixed(4)}</strong> (${esc(dStr)}) · ${esc(p.suite)}</div>
          <div class="mono" style="color:var(--muted)">${esc(p.n_songs)} songs · Guard: ${p.guardrails_pass ? "PASS" : "FAIL"} · click for diff</div>`;
        tooltipEl.style.left = `${Math.min(r.width - 260, Math.max(8, best.x + 12))}px`;
        tooltipEl.style.top = `${Math.max(8, best.y - 44)}px`;
        tooltipEl.classList.remove("hidden");
      });
      canvas.addEventListener("mouseleave", () => tooltipEl.classList.add("hidden"));
      canvas.addEventListener("click", ev => {
        const hits = canvas._hitPoints || [];
        if (!hits.length || !canvas._onPointClick) return;
        const r = canvas.getBoundingClientRect();
        const mx = ev.clientX - r.left, my = ev.clientY - r.top;
        let best = null, bestD = 26;
        hits.forEach(c => {
          const d = Math.hypot(c.x - mx, c.y - my);
          if (d < bestD) { bestD = d; best = c; }
        });
        if (best) canvas._onPointClick(best.p);
      });
    }
  }

  function extractCurveValue(ep, metric, seriesKind) {
    if (metric === "loss") {
      if (seriesKind === "train") return ep.train_loss ?? ep.tr_ce ?? ep.tr_loss ?? ep.loss ?? null;
      return ep.val_metric ?? ep.ema_val_loss ?? ep.val_loss ?? ep.val_nll ?? null;
    }
    if (metric === "slot_f1") return ep.slot_f1_max ?? ep.slot_f1_05 ?? null;
    if (metric === "acc") return ep.ema_acc ?? ep.acc ?? ep.kind ?? null;
    if (metric === "gpu_s") return ep.gpu_s ?? null;
    return null;
  }

  function drawTrainingCurvesCanvas(canvas, tooltipEl, opts) {
    const { runs, metric, xAxisMode } = opts;
    const { ctx, w, h } = setupCanvas(canvas);
    const fgMuted = cssVar("--muted", "#8b9bb4");
    const gridCol = cssVar("--grid-line", "rgba(148,163,184,0.12)");
    const good = cssVar("--good", "#10b981");
    const bad = cssVar("--bad", "#ff3b5c");

    const validRuns = (runs || []).filter(r => r && r.epochs && r.epochs.length);
    if (!validRuns.length) {
      ctx.fillStyle = fgMuted;
      ctx.font = "12px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Select a training run with parsed [ep N/M] logs to inspect curves", w / 2, h / 2);
      canvas._curveSeries = [];
      return;
    }

    const ml = 60, mr = 24, mt = 24, mb = 32;
    const pw = w - ml - mr, ph = h - mt - mb;
    const singleMode = validRuns.length === 1;

    const allX = [], allY = [];
    const prepared = validRuns.map((run, idx) => {
      const maxEp = Math.max(1, run.epochs[run.epochs.length - 1].total || run.epochs[run.epochs.length - 1].ep);
      const valPts = [], trPts = [];
      run.epochs.forEach(ep => {
        const x = xAxisMode === "norm" ? (ep.ep / maxEp) * 100 : ep.ep;
        const vy = extractCurveValue(ep, metric, "val");
        if (typeof vy === "number" && Number.isFinite(vy)) {
          valPts.push({ x, y: vy, ep: ep.ep, total: ep.total });
          allX.push(x); allY.push(vy);
        }
        if (singleMode && metric === "loss") {
          const ty = extractCurveValue(ep, metric, "train");
          if (typeof ty === "number" && Number.isFinite(ty)) {
            trPts.push({ x, y: ty, ep: ep.ep, total: ep.total });
            allX.push(x); allY.push(ty);
          }
        }
      });
      return { run, color: PALETTE[idx % PALETTE.length], valPts, trPts };
    });

    if (!allY.length) {
      ctx.fillStyle = fgMuted;
      ctx.font = "12px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`Selected run(s) do not emit '${metric}' values`, w / 2, h / 2);
      return;
    }

    const minX = Math.min(...allX), maxX = Math.max(...allX);
    const minY = Math.min(...allY), maxY = Math.max(...allY);
    const padY = Math.max((maxY - minY) * 0.14, 0.004);
    const loY = Math.max(0, minY - padY), hiY = maxY + padY;
    const spanX = Math.max(MIN_SPAN_COARSE, maxX - minX);
    const spanY = Math.max(MIN_SPAN_FINE, hiY - loY);
    const xPos = x => ml + ((x - minX) / spanX) * pw;
    const yPos = y => mt + (1 - (y - loY) / spanY) * ph;

    // Grid
    ctx.strokeStyle = gridCol;
    ctx.lineWidth = 1;
    ctx.font = "10.5px ui-monospace, monospace";
    ctx.fillStyle = fgMuted;
    for (let i = 0; i <= 5; i++) {
      const v = loY + (spanY * i) / 5;
      const y = yPos(v);
      ctx.beginPath(); ctx.moveTo(ml, y); ctx.lineTo(w - mr, y); ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(metric === "gpu_s" ? `${v.toFixed(1)}s` : v.toFixed(4), ml - 7, y + 3.5);
    }
    for (let i = 0; i <= 5; i++) {
      const xv = minX + (spanX * i) / 5;
      const x = xPos(xv);
      ctx.beginPath(); ctx.moveTo(x, mt); ctx.lineTo(x, h - mb); ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText(xAxisMode === "norm" ? `${Math.round(xv)}%` : `ep ${Math.round(xv)}`, x, h - 10);
    }

    // Single-run generalization gap shading + Best @ Ep marker + Overtrain tail highlight
    if (singleMode && metric === "loss") {
      const item = prepared[0];
      const trByEp = new Map(item.trPts.map(p => [p.ep, p]));
      const paired = item.valPts.filter(vp => trByEp.has(vp.ep)).map(vp => ({ vp, tp: trByEp.get(vp.ep) }));
      if (paired.length >= 2) {
        ctx.beginPath();
        paired.forEach((pair, i) => {
          const x = xPos(pair.vp.x), y = yPos(pair.vp.y);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        for (let i = paired.length - 1; i >= 0; i--) {
          ctx.lineTo(xPos(paired[i].tp.x), yPos(paired[i].tp.y));
        }
        ctx.closePath();
        ctx.fillStyle = item.run.overtrain && item.run.overtrain.flag
          ? "rgba(245, 158, 11, 0.14)"
          : "rgba(56, 189, 248, 0.11)";
        ctx.fill();
      }
      // Train curve (dashed slate/cyan)
      if (item.trPts.length >= 2) {
        ctx.save();
        ctx.setLineDash([5, 3]);
        ctx.strokeStyle = fgMuted;
        ctx.lineWidth = 1.7;
        ctx.beginPath();
        item.trPts.forEach((p, i) => {
          const x = xPos(p.x), y = yPos(p.y);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.restore();
      }
      // Best @ Ep vertical marker
      const bestEp = item.run.best_ep;
      const bestPt = item.valPts.find(p => p.ep === bestEp);
      if (bestPt) {
        const bx = xPos(bestPt.x);
        ctx.save();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = good;
        ctx.lineWidth = 1.3;
        ctx.beginPath(); ctx.moveTo(bx, mt); ctx.lineTo(bx, h - mb); ctx.stroke();
        ctx.restore();
        ctx.fillStyle = good;
        ctx.textAlign = bx > w - 140 ? "right" : "left";
        ctx.fillText(`Best @ Ep ${bestEp} (${bestPt.y.toFixed(4)})`, bx + (bx > w - 140 ? -6 : 6), mt + 13);
      }
    }

    // Draw primary val / metric lines
    prepared.forEach(item => {
      if (item.valPts.length < 1) return;
      ctx.beginPath();
      item.valPts.forEach((p, i) => {
        const x = xPos(p.x), y = yPos(p.y);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = item.color;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      // Highlight diverging overfit tail in crimson on single-run loss
      if (singleMode && metric === "loss" && item.run.overtrain && item.run.overtrain.flag) {
        const bestEp = item.run.best_ep;
        const tail = item.valPts.filter(p => p.ep >= bestEp);
        if (tail.length >= 2) {
          ctx.beginPath();
          tail.forEach((p, i) => {
            const x = xPos(p.x), y = yPos(p.y);
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          });
          ctx.strokeStyle = bad;
          ctx.lineWidth = 2.6;
          ctx.stroke();
        }
      }

      item.valPts.forEach(p => {
        ctx.beginPath();
        ctx.arc(xPos(p.x), yPos(p.y), 2.8, 0, Math.PI * 2);
        ctx.fillStyle = (singleMode && metric === "loss" && p.ep === item.run.best_ep) ? good : item.color;
        ctx.fill();
      });
    });

    canvas._curveMeta = { prepared, xPos, yPos, ml, mr, mt, mb, w, h, minX, spanX, metric, singleMode };
    if (!canvas._boundCurveEvents) {
      canvas._boundCurveEvents = true;
      canvas.addEventListener("mousemove", ev => {
        const meta = canvas._curveMeta;
        if (!meta || !meta.prepared.length) return;
        const r = canvas.getBoundingClientRect();
        const mx = ev.clientX - r.left;
        if (mx < meta.ml || mx > meta.w - meta.mr) {
          tooltipEl.classList.add("hidden");
          return;
        }
        const targetX = meta.minX + ((mx - meta.ml) / (meta.w - meta.ml - meta.mr)) * meta.spanX;
        const rows = [];
        meta.prepared.forEach(item => {
          if (!item.valPts.length) return;
          let nearest = item.valPts[0];
          item.valPts.forEach(p => {
            if (Math.abs(p.x - targetX) < Math.abs(nearest.x - targetX)) nearest = p;
          });
          let extra = "";
          if (meta.singleMode && meta.metric === "loss") {
            const tp = item.trPts.find(t => t.ep === nearest.ep);
            if (tp) extra = ` · tr ${tp.y.toFixed(4)} · gap ${(nearest.y - tp.y >= 0 ? "+" : "")}${(nearest.y - tp.y).toFixed(4)}`;
          }
          rows.push(`<div class="mono"><span class="overlay-swatch" style="background:${item.color}"></span> ${esc(item.run.run_name.slice(0, 26))} ep ${esc(nearest.ep)}: <strong>${nearest.y.toFixed(4)}</strong>${esc(extra)}</div>`);
        });
        tooltipEl.innerHTML = rows.join("");
        tooltipEl.style.left = `${Math.min(r.width - 290, Math.max(8, mx + 14))}px`;
        tooltipEl.style.top = "14px";
        tooltipEl.classList.remove("hidden");
      });
      canvas.addEventListener("mouseleave", () => tooltipEl.classList.add("hidden"));
    }
  }

  function renderSwarmTopologySvg(swarm, lanes) {
    const members = Object.entries((swarm && swarm.members) || {}).filter(([, m]) => !m.killed);
    if (!members.length) {
      return '<div class="mono" style="padding:24px;color:var(--muted);text-align:center">Standalone autoresearch mode (no active swarm dir detected)</div>';
    }
    const groups = {
      coordinator: members.filter(([, m]) => m.group === "coordinator"),
      lane: members.filter(([, m]) => m.group === "lane"),
      research: members.filter(([, m]) => m.group === "research"),
      coder: members.filter(([, m]) => m.group === "coder"),
      watcher: members.filter(([, m]) => m.group === "watcher"),
    };
    const cols = [
      { key: "lane", label: "Compute Lanes", items: groups.lane },
      { key: "research", label: "Research & Analysis", items: groups.research },
      { key: "coder", label: "Coders", items: groups.coder },
      { key: "watcher", label: "Watchers", items: groups.watcher },
    ].filter(c => c.items.length > 0);

    const W = 760, colW = cols.length ? (W - 32) / cols.length : 220;
    const maxRows = Math.max(1, ...cols.map(c => c.items.length));
    const H = Math.max(220, 118 + maxRows * 68);
    const coord = groups.coordinator[0] || ["coordinator", { state: "working", model_display_name: "Coordinator", ctx_pct: 0 }];
    const cx = W / 2, cy = 40;

    const ringColor = st => st === "working" || st === "running" ? "var(--good)" : (st === "waiting" ? "var(--accent)" : "var(--muted)");
    let edges = "", nodes = "";

    const drawNode = (name, m, x, y, width) => {
      const pct = Math.max(0, Math.min(100, Number(m.ctx_pct || 0)));
      const rad = 11, circ = 2 * Math.PI * rad, dash = (pct / 100) * circ;
      const stroke = ringColor(m.state);
      const tier = (m.model_display_name || "").slice(0, 14);
      return `<g class="topo-node" data-member="${esc(name)}" style="cursor:pointer" transform="translate(${(x - width / 2).toFixed(1)},${(y - 24).toFixed(1)})">
        <rect width="${width}" height="48" rx="8" fill="var(--surface-2)" stroke="${stroke}" stroke-width="${m.state === "working" || m.state === "running" ? 1.8 : 1}"/>
        <circle cx="20" cy="24" r="${rad}" fill="none" stroke="var(--surface-3)" stroke-width="3"/>
        <circle cx="20" cy="24" r="${rad}" fill="none" stroke="${pct > 80 ? "var(--warn)" : stroke}" stroke-width="3" stroke-dasharray="${dash.toFixed(1)} ${circ.toFixed(1)}" transform="rotate(-90 20 24)"/>
        <text x="38" y="20" fill="var(--fg)" font-size="11.5" font-weight="700" font-family="var(--mono)">${esc(name.slice(0, 17))}</text>
        <text x="38" y="36" fill="var(--muted)" font-size="10" font-family="var(--mono)">${esc(m.state)} · ${esc(tier)}${pct ? ` · ${Math.round(pct)}%` : ""}</text>
      </g>`;
    };

    nodes += drawNode(coord[0], coord[1], cx, cy, 210);
    cols.forEach((col, ci) => {
      const colX = 16 + colW * ci + colW / 2;
      nodes += `<text x="${colX.toFixed(1)}" y="88" text-anchor="middle" fill="var(--muted)" font-size="10.5" font-weight="700" font-family="var(--sans)">${esc(col.label)}</text>`;
      col.items.forEach(([name, m], ri) => {
        const ny = 122 + ri * 64;
        edges += `<path d="M${cx},${cy + 24} C${cx},${cy + 58} ${colX.toFixed(1)},${ny - 38} ${colX.toFixed(1)},${ny - 24}" fill="none" stroke="var(--border-strong)" stroke-width="1.2"/>`;
        nodes += drawNode(name, m, colX, ny, Math.min(176, colW - 12));
      });
    });

    const laneCount = (lanes || []).filter(l => l.status === "RUNNING").length;
    return `<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block;min-width:560px">
      ${edges}${nodes}
      <text x="${W - 12}" y="${H - 8}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">${members.length} live members · ${laneCount} active compute lane(s)</text>
    </svg>`;
  }

  global.DashCharts = {
    PALETTE,
    renderMiniSparklineSvg,
    renderHwSparklineSvg,
    drawTrajectoryCanvas,
    drawTrainingCurvesCanvas,
    renderSwarmTopologySvg,
  };
})(window);
