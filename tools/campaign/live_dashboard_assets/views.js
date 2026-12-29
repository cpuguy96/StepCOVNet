/* View & drawer renderers for StepCOVNet Precision Telemetry v2 */
(function (global) {
  "use strict";

  function esc(val) {
    return String(val == null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function setHtmlIfChanged(el, html) {
    if (!el || el._lastHtml === html) return;
    const prevTop = el.scrollTop;
    el.innerHTML = html;
    el._lastHtml = html;
    if (prevTop > 0) el.scrollTop = prevTop;
  }

  function setSelectIfChanged(selectEl, optsHtml, selectedVal) {
    if (!selectEl) return;
    if (selectEl._lastOptsHtml !== optsHtml) {
      selectEl.innerHTML = optsHtml;
      selectEl._lastOptsHtml = optsHtml;
    }
    if (selectedVal != null && selectEl.value !== String(selectedVal)) {
      selectEl.value = String(selectedVal);
    }
  }

  function fmtNum(v, digits) {
    return typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "--";
  }

  function fmtPct(v) {
    return typeof v === "number" && Number.isFinite(v) ? `${(v * 100).toFixed(2)}%` : "--";
  }

  function badgeClassForStatus(st) {
    const up = String(st || "").toUpperCase();
    if (up === "RUNNING" || up === "ACTIVE" || up === "VERIFIED" || up === "WORKING") return "badge-good";
    if (up === "ERROR" || up === "FAIL" || up === "FALSIFIED" || up === "HOT") return "badge-bad";
    if (up === "WARN" || up === "STALE" || up === "QUEUED") return "badge-warn";
    if (up === "DONE" || up === "READY" || up === "PULLED") return "badge-accent";
    return "badge-muted";
  }

  function renderHeader(state, ui) {
    const title = (state.swarm && state.swarm.title) || "StepCOVNet Mission Control";
    document.getElementById("swarmTitle").textContent = title;

    const git = (state.system && state.system.git) || {};
    const ahead = typeof git.ahead_of_origin === "number" && git.ahead_of_origin > 0 ? ` +${git.ahead_of_origin}` : "";
    const dirty = git.dirty_count > 0 ? ` · ${git.dirty_count} dirty` : "";
    document.getElementById("gitPill").textContent = `HEAD ${git.head || "--"}${ahead}${dirty}`;

    const colab = state.colab || {};
    const cu = colab.cu_balance;
    const floor = colab.cu_floor || 150;
    const cuEl = document.getElementById("cuText");
    const cuFill = document.getElementById("cuFill");
    if (typeof cu === "number") {
      const rateStr = typeof colab.cu_rate === "number" ? ` (${colab.cu_rate.toFixed(1)}/h)` : "";
      cuEl.textContent = `CU ${cu.toFixed(1)}${rateStr}`;
      const pct = Math.max(0, Math.min(100, (cu / 500) * 100));
      cuFill.style.width = `${pct.toFixed(1)}%`;
      cuFill.className = "cu-fill" + (cu < floor ? " crit" : (cu < floor * 1.25 ? " low" : ""));
    } else {
      cuEl.textContent = "CU --";
      cuFill.style.width = "0%";
      cuFill.className = "cu-fill";
    }

    const gpu = state.system && state.system.gpu;
    document.getElementById("gpuPill").textContent = gpu
      ? `GPU ${Math.round(gpu.util_pct)}% · ${(gpu.vram_used_mb / 1024).toFixed(1)}/${(gpu.vram_total_mb / 1024).toFixed(0)}G`
      : "GPU offline";

    const mem = state.system && state.system.mem;
    document.getElementById("ramPill").textContent = mem
      ? `RAM ${(mem.avail_mb / 1024).toFixed(1)}/${(mem.total_mb / 1024).toFixed(0)}G free`
      : "RAM --";

    const burn = state.burn || {};
    const eqM = typeof burn.eq_per_hr === "number" && burn.eq_per_hr > 0 ? `${(burn.eq_per_hr / 1e6).toFixed(2)}M eq/h` : "";
    const cacheStr = typeof burn.cache_hit_pct === "number" && burn.cache_hit_pct > 0 ? ` · ${burn.cache_hit_pct.toFixed(0)}% cache` : "";
    const oodN = ((state.e2e && state.e2e.ood_reports) || []).length;
    document.getElementById("navMeta").textContent = [eqM + cacheStr, oodN ? `${oodN} OOD firewalled` : ""].filter(Boolean).join(" · ");
    ui.updateAgo();
  }

  function renderOverview(state, ui) {
    // 1. Hero E2E Quality Trajectory Canvas
    const e2e = state.e2e || {};
    const allTraj = e2e.trajectory || [];
    if (ui.trajSuite === "auto" && allTraj.length) {
      const latestCand = allTraj.slice().reverse().find(r => r.kind === "candidate" && r.suite !== "fast")
        || allTraj.slice().reverse().find(r => r.suite === "id_mg")
        || allTraj.slice().reverse().find(r => r.suite === "allpad");
      ui.trajSuite = latestCand ? latestCand.suite : "all";
      const suiteSel = document.getElementById("trajSuiteSelect");
      if (suiteSel && suiteSel.value !== ui.trajSuite) suiteSel.value = ui.trajSuite;
    }
    const suite = ui.trajSuite === "auto" ? "all" : ui.trajSuite;
    const pts = suite === "all" ? allTraj : allTraj.filter(r => r.suite === suite);
    let baselineScore = null;
    const baselines = e2e.baselines_by_suite || {};
    const chosenBaseId = suite === "all"
      ? (baselines.id_mg || baselines.allpad || baselines.general || "")
      : (baselines[suite] || "");
    const baseObj = allTraj.find(r => r.id === chosenBaseId);
    if (baseObj) baselineScore = baseObj.e2e_score;

    const canvas = document.getElementById("trajCanvas");
    const tooltip = document.getElementById("trajTooltip");
    global.DashCharts.drawTrajectoryCanvas(canvas, tooltip, {
      points: pts,
      baselineScore,
      scaleMode: ui.trajScale,
      onPointClick: pt => ui.openE2EDiffDrawer(pt),
    });

    const latest = pts.length ? pts[pts.length - 1] : null;
    const best = pts.length ? pts.reduce((a, b) => (b.e2e_score > a.e2e_score ? b : a), pts[0]) : null;
    document.getElementById("trajFooter").innerHTML = latest
      ? `<span class="mono">Latest: <strong>${esc(latest.label)}</strong> (${latest.e2e_score.toFixed(4)}, <span class="${latest.delta_bps >= 0 ? "pos" : "neg"}">${latest.delta_bps >= 0 ? "+" : ""}${latest.delta_bps.toFixed(1)} bps</span>)</span>
         <span class="mono">Top ID: <strong>${best.e2e_score.toFixed(4)}</strong> (${esc(best.suite)}) · ${pts.length} General-ID reports (Blind OOD isolated)</span>`
      : `<span class="mono">Waiting for General-ID E2E reports in experiments/e2e/ or _tmp/e2e_*.json</span>`;

    // 2. Live Compute Lanes (right 40%)
    const lanes = state.compute_lanes || [];
    const activeCount = lanes.filter(l => l.status === "RUNNING").length;
    document.getElementById("lanesSummary").textContent = `${activeCount}/${lanes.length} active`;
    const colabUtc = (state.colab && state.colab.updated_utc) || "";
    document.getElementById("colabAgeBadge").textContent = colabUtc ? `Colab ${colabUtc.slice(11, 19)}Z` : "Local only";

    const stack = document.getElementById("computeLanesStack");
    setHtmlIfChanged(stack, lanes.map(l => {
      const hasProg = typeof l.progress_done === "number" && typeof l.progress_total === "number" && l.progress_total > 0;
      const pct = hasProg ? Math.min(100, Math.round((100 * l.progress_done) / l.progress_total)) : 0;
      const ot = l.overtrain && l.overtrain.flag;
      const rf = l.roofline && l.roofline.state && l.roofline.state !== "unknown" ? l.roofline : null;
      const etaTxt = typeof l.eta_min === "number" ? `ETA ${l.eta_min.toFixed(1)}m` : "";
      const progTxt = hasProg ? `${l.progress_done}/${l.progress_total}` : (l.status === "RUNNING" ? "active" : "--");
      const valTxt = typeof l.best_val_loss === "number" ? `best ${l.best_val_loss.toFixed(4)}` : "";
      const f1Txt = typeof l.best_slot_f1 === "number" ? `F1 ${l.best_slot_f1.toFixed(4)}` : "";
      const spark = global.DashCharts.renderMiniSparklineSvg(l.sparkline, ot);
      return `<div class="lane-card ${l.status === "RUNNING" ? "running" : ""} ${ot ? "overtrain" : ""}">
        <div class="lane-top">
          <span class="lane-name">${esc(l.lane_name)} <span class="badge badge-muted">${esc(l.accelerator)}</span></span>
          <div class="ctrl-group">
            ${ot ? `<span class="badge badge-warn" title="${esc(l.overtrain.label)}">OVERTRAIN</span>` : ""}
            ${rf ? `<span class="badge ${badgeClassForStatus(rf.state)}">${esc(rf.label)}</span>` : ""}
            <span class="badge ${badgeClassForStatus(l.status)}">${esc(l.status)} ${esc(progTxt)}</span>
          </div>
        </div>
        <div class="lane-mid">
          <div style="min-width:0">
            <div class="lane-run-title" title="${esc(l.run_name)}">${esc(l.run_name)}</div>
            <div class="lane-metrics mono">
              ${valTxt ? `<span>${valTxt}</span>` : ""}
              ${f1Txt ? `<span>${f1Txt}</span>` : ""}
              ${etaTxt ? `<span class="pos">${etaTxt}</span>` : ""}
              ${l.detail && !valTxt ? `<span>${esc(l.detail.slice(0, 48))}</span>` : ""}
            </div>
          </div>
          <div class="lane-spark">${spark}</div>
        </div>
        ${hasProg ? `<div class="progress-track"><div class="progress-fill ${ot ? "warn" : (l.status === "RUNNING" ? "good" : "")}" style="width:${pct}%"></div></div>` : ""}
        <div class="lane-actions">
          <span class="mono" style="font-size:10.5px;color:var(--muted)">${l.age_s != null ? `log ${Math.round(l.age_s)}s ago` : ""}</span>
          <div class="ctrl-group">
            ${l.run_id && (l.sparkline || []).length ? `<button type="button" class="link-btn" data-open-curve="${esc(l.run_id)}">Curves</button>` : ""}
            ${l.run_id ? `<button type="button" class="link-btn" data-open-log="${esc(l.run_id)}">Live Log</button>` : ""}
          </div>
        </div>
      </div>`;
    }).join(""));

    // 3. Dynamic Pipeline Stage Strip
    const stages = state.pipeline_stages || [];
    setHtmlIfChanged(document.getElementById("pipelineStageStrip"), stages.map(s => `
      <button type="button" class="stage-card" data-stage-id="${esc(s.id)}">
        <div class="stage-top">
          <span class="stage-title">${esc(s.title)}</span>
          <div class="ctrl-group" style="gap:4px">
            ${s.overtrain_flag ? `<span class="badge badge-warn" title="${esc(s.overtrain_label || "Overtrain tail detected")}">OVERTRAIN</span>` : ""}
            <span class="badge ${badgeClassForStatus(s.status)}">${esc(s.status)}</span>
          </div>
        </div>
        <div class="stage-headline" title="${esc(s.headline)}">${esc(s.headline)}</div>
        <div class="stage-counts mono">${s.run_count} runs · ${s.win_count} wins · ${s.falsified_count} falsified</div>
      </button>
    `).join(""));

    // 4. Live Workers & ML Milestones
    const swarm = state.swarm || {};
    const counts = swarm.counts || {};
    const activeWorkers = counts.active || 0;
    const liveTotal = counts.live_total || 0;
    document.getElementById("workerCountSummary").textContent = swarm.mode === "swarm"
      ? `${activeWorkers} active (${counts.working || 0} working · ${counts.lane_running || 0} lane running) · ${counts.waiting || 0} waiting · ${liveTotal} live`
      : `Standalone autoresearch mode · ${activeCount} active compute lane(s)`;

    const liveMembers = Object.entries(swarm.members || {}).filter(([, m]) => !m.killed);
    setHtmlIfChanged(document.getElementById("workerStatusStrip"), liveMembers.length
      ? liveMembers.map(([name, m]) => `
          <button type="button" class="worker-chip" data-member="${esc(name)}">
            <span class="state-ring ${esc(m.state)}"></span>
            <span class="mono" style="font-weight:600">${esc(name)}</span>
            <span class="badge badge-muted">${esc(m.state)}</span>
          </button>
        `).join("")
      : `<div class="mono" style="color:var(--muted);font-size:11.5px">No active swarm roster (standalone mode)</div>`);

    const msgs = (swarm.messages || []).slice().reverse();
    const filteredMsgs = ui.msFilter === "ml"
      ? msgs.filter(m => !m.is_meta_chatter && (m.is_ml_milestone || m.is_alert))
      : msgs;
    setHtmlIfChanged(document.getElementById("milestoneList"), filteredMsgs.length
      ? filteredMsgs.slice(0, 14).map(m => `
          <div class="ms-row">
            <span class="badge ${m.is_alert ? "badge-bad" : (m.category === "done" ? "badge-good" : "badge-accent")}">${esc(m.category)}</span>
            <span class="mono" style="color:var(--muted)">${esc(m.agent)}</span>
            <span class="ms-text" title="${esc(m.summary)}">${esc(m.summary)}</span>
          </div>
        `).join("")
      : `<div class="mono" style="color:var(--muted);font-size:11.5px;padding:6px">No ML milestones or alerts recorded yet</div>`);
  }

  function renderTrainingCurves(state, ui) {
    const runs = state.training_runs || [];
    if (!ui.primaryRunId && runs.length) {
      const running = runs.find(r => r.status === "RUNNING") || runs.find(r => r.overtrain && r.overtrain.flag) || runs[0];
      ui.primaryRunId = running.id;
    }

    // Active / quick pills
    const quickRuns = runs.slice(0, 5);
    document.getElementById("curveQuickPills").innerHTML = quickRuns.map(r => {
      const ot = r.overtrain && r.overtrain.flag ? " ⚠" : "";
      const active = r.id === ui.primaryRunId ? "active" : "";
      return `<button type="button" class="pill-btn ${active}" data-pick-run="${esc(r.id)}" title="${esc(r.run_name)}">${esc(r.run_name.slice(0, 22))}${ot}</button>`;
    }).join("");

    // Grouped select (preserve open dropdown across background polls)
    const sel = document.getElementById("curveRunSelect");
    const bySource = new Map();
    runs.forEach(r => {
      const k = r.source || "Other";
      if (!bySource.has(k)) bySource.set(k, []);
      bySource.get(k).push(r);
    });
    const runOptsHtml = Array.from(bySource.entries()).map(([src, list]) =>
      `<optgroup label="${esc(src)}">${list.map(r => {
        const eps = r.epochs || [];
        const epStr = eps.length ? `ep ${eps[eps.length - 1].ep}/${eps[eps.length - 1].total}` : "";
        const ot = r.overtrain && r.overtrain.flag ? " [OVERTRAIN]" : "";
        return `<option value="${esc(r.id)}">${esc(r.run_name)} (${esc(epStr)})${ot}</option>`;
      }).join("")}</optgroup>`
    ).join("");
    setSelectIfChanged(sel, runOptsHtml, ui.primaryRunId);

    // Multi-run overlay chips (primary + up to 3 comparison runs)
    const activeIds = [ui.primaryRunId, ...ui.overlayRunIds.filter(id => id !== ui.primaryRunId)].filter(Boolean).slice(0, 4);
    const activeRuns = activeIds.map(id => runs.find(r => r.id === id)).filter(Boolean);
    document.getElementById("overlayBar").innerHTML = `<span class="mono" style="font-size:11px;color:var(--muted)">Compare (up to 4):</span>` +
      runs.slice(0, 8).map(r => {
        const idx = activeIds.indexOf(r.id);
        const checked = idx >= 0;
        const swatch = checked ? global.DashCharts.PALETTE[idx % global.DashCharts.PALETTE.length] : "var(--border-strong)";
        return `<label class="overlay-chip">
          <input type="checkbox" data-overlay-id="${esc(r.id)}" ${checked ? "checked" : ""} ${r.id === ui.primaryRunId ? "disabled" : ""} />
          <span class="overlay-swatch" style="background:${swatch}"></span>
          <span class="mono">${esc(r.run_name.slice(0, 24))}</span>
        </label>`;
      }).join("");

    // Overtrain banner for primary run
    const primary = activeRuns[0];
    const banner = document.getElementById("overtrainBanner");
    if (primary && primary.overtrain && primary.overtrain.flag) {
      banner.innerHTML = `<span>OVERTRAIN TAIL DETECTED · <strong>${esc(primary.run_name)}</strong> · ${esc(primary.overtrain.label)}</span>
        <span class="mono">Consider early stopping / stronger regularization</span>`;
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }

    global.DashCharts.drawTrainingCurvesCanvas(
      document.getElementById("curveCanvas"),
      document.getElementById("curveTooltip"),
      { runs: activeRuns, metric: ui.curveMetric, xAxisMode: ui.curveXAxis }
    );

    const statsEl = document.getElementById("curveStatsRow");
    if (primary) {
      const eps = primary.epochs || [];
      const last = eps.length ? eps[eps.length - 1] : {};
      statsEl.innerHTML = [
        ["Primary Run", primary.run_name],
        ["Progress", eps.length ? `Ep ${last.ep}/${last.total} (${primary.status})` : primary.status],
        ["Best Val Loss", primary.best_val_loss != null ? `${primary.best_val_loss.toFixed(5)} @ Ep ${primary.best_ep || "--"}` : "--"],
        ["Best Slot F1 / Acc", primary.best_slot_f1 != null ? primary.best_slot_f1.toFixed(5) : (primary.best_acc != null ? fmtPct(primary.best_acc) : "--")],
        ["Steady Speed", primary.steady_gpu_s != null ? `${primary.steady_gpu_s.toFixed(2)}s/ep (${(primary.roofline || {}).label || ""})` : "--"],
        ["ETA", primary.eta_min != null ? `${primary.eta_min.toFixed(1)} min` : (primary.status === "DONE" ? "Complete" : "--")],
      ].map(([k, v]) => `<div class="stat-box"><div class="stat-k">${esc(k)}</div><div class="stat-v mono" title="${esc(v)}">${esc(v)}</div></div>`).join("");
    } else {
      statsEl.innerHTML = "";
    }
  }

  function renderSwarmView(state, ui) {
    const swarm = state.swarm || {};
    document.getElementById("swarmModeBadge").textContent = swarm.mode === "swarm"
      ? `Swarm · seq #${swarm.head_seq || 0}`
      : "Standalone";
    document.getElementById("swarmTopologySvg").innerHTML = global.DashCharts.renderSwarmTopologySvg(
      swarm,
      state.compute_lanes || []
    );

    // Hardware ring buffer sparklines
    const hist = state.hw_history || [];
    document.getElementById("hwRingMeta").textContent = `${hist.length} samples retained`;
    const last = hist.length ? hist[hist.length - 1] : {};
    const hwCards = [
      ["GPU Util", "gpu_util", "#38bdf8", "%", last.gpu_util != null ? `${Math.round(last.gpu_util)}%` : "--"],
      ["VRAM Used", "vram_gib", "#c084fc", "G", last.vram_gib != null ? `${last.vram_gib.toFixed(2)} GiB` : "--"],
      ["Host RAM Free", "ram_free_gib", "#10b981", "G", last.ram_free_gib != null ? `${last.ram_free_gib.toFixed(1)} GiB` : "--"],
      ["Swarm Burn", "eq_m_per_hr", "#f59e0b", "M", last.eq_m_per_hr != null ? `${last.eq_m_per_hr.toFixed(2)}M eq/h` : "--"],
    ];
    document.getElementById("hwSparkGrid").innerHTML = hwCards.map(([lbl, key, col, unit, nowTxt]) => `
      <div class="hw-card">
        <div class="hw-card-top"><span>${esc(lbl)}</span><strong class="mono">${esc(nowTxt)}</strong></div>
        ${global.DashCharts.renderHwSparklineSvg(hist, key, col, unit)}
      </div>
    `).join("");

    const locks = (state.system && state.system.locks) || [];
    document.getElementById("locksBox").innerHTML = `<div style="font-weight:700;color:var(--fg);margin-bottom:4px">Active Locks (${locks.length})</div>` +
      (locks.length ? locks.map(lk => `<div class="mono">${esc(lk)}</div>`).join("") : `<div class="mono">No active StepCOVNet flock locks</div>`);

    // Experiment & Hypothesis Explorer
    const q = (ui.expSearch || "").toLowerCase();
    const stg = ui.expStage;
    const st = ui.expStatus;
    const exps = (state.experiments || []).filter(item => {
      if (stg !== "all" && item.stage !== stg) return false;
      if (st !== "all" && item.status !== st) return false;
      if (q && !`${item.title} ${item.detail} ${item.source} ${item.stage}`.toLowerCase().includes(q)) return false;
      return true;
    });
    setHtmlIfChanged(document.getElementById("expExplorerList"), exps.length
      ? exps.slice(0, 60).map((item, idx) => `
          <div class="exp-row" data-exp-idx="${idx}">
            <div class="exp-row-top">
              <span class="exp-title">${esc(item.title)}</span>
              <div class="ctrl-group">
                <span class="badge badge-muted">${esc(item.stage)}</span>
                <span class="badge ${badgeClassForStatus(item.status)}">${esc(item.status)}</span>
              </div>
            </div>
            <div class="exp-detail">${esc(item.detail.slice(0, 180))}</div>
          </div>
        `).join("")
      : `<div class="mono" style="color:var(--muted);padding:12px">No matching experiments or hypotheses</div>`);
    ui._filteredExperiments = exps;

    // Searchable Board Stream
    const bq = (ui.boardSearch || "").toLowerCase();
    const msgs = (swarm.messages || []).slice().reverse().filter(m => {
      if (!bq) return true;
      return `${m.agent} ${m.summary} ${m.text || ""}`.toLowerCase().includes(bq);
    });
    document.getElementById("boardMeta").textContent = `${msgs.length} messages`;
    setHtmlIfChanged(document.getElementById("boardStream"), msgs.slice(0, 60).map(m => `
      <div class="board-row">
        <div class="exp-row-top">
          <span class="mono" style="font-weight:700">#${esc(m.seq)} · ${esc(m.agent)}</span>
          <span class="badge ${m.is_alert ? "badge-bad" : (m.category === "done" ? "badge-good" : "badge-muted")}">${esc(m.category)}</span>
        </div>
        <div class="exp-detail">${esc(m.summary)}</div>
      </div>
    `).join(""));
  }

  function renderE2EView(state, ui) {
    const e2e = state.e2e || {};
    const allReports = e2e.reports || [];
    const idReports = e2e.id_reports || [];
    const oodReports = e2e.ood_reports || [];

    // Populate baseline/candidate selectors if empty
    const baseSel = document.getElementById("diffBaseSelect");
    const candSel = document.getElementById("diffCandSelect");
    if (allReports.length && (!ui.diffBaseId || !allReports.some(r => r.id === ui.diffBaseId))) {
      const bMap = e2e.baselines_by_suite || {};
      ui.diffBaseId = bMap.id_mg || bMap.allpad || (idReports[0] && idReports[0].id) || allReports[0].id;
    }
    if (allReports.length && (!ui.diffCandId || !allReports.some(r => r.id === ui.diffCandId))) {
      const baseObj = allReports.find(r => r.id === ui.diffBaseId);
      const sameSuite = idReports.filter(r => r.id !== ui.diffBaseId && (!baseObj || r.suite === baseObj.suite));
      const pool = sameSuite.length ? sameSuite : idReports.filter(r => r.id !== ui.diffBaseId);
      const top = pool.length
        ? pool.reduce((a, b) => (b.e2e_score > a.e2e_score ? b : a), pool[0])
        : (idReports[0] || allReports[0]);
      ui.diffCandId = top.id;
    }

    const optsHtml = allReports.map(r => {
      const tag = r.is_ood ? "[OOD] " : `[${r.suite}] `;
      return `<option value="${esc(r.id)}">${esc(tag + r.label)} (${r.e2e_score.toFixed(4)})</option>`;
    }).join("");
    setSelectIfChanged(baseSel, optsHtml, ui.diffBaseId);
    setSelectIfChanged(candSel, optsHtml, ui.diffCandId);

    // Scoreboard table
    const rows = ui.scoreboardMode === "ood" ? oodReports : idReports;
    setHtmlIfChanged(document.getElementById("e2eScoreboardBody"), rows.length
      ? rows.map(r => {
          const m = (r.modes && r.modes.e2e) || {};
          const dStr = typeof r.delta_bps === "number" ? `${r.delta_bps >= 0 ? "+" : ""}${r.delta_bps.toFixed(1)}` : "--";
          return `<tr class="clickable" data-pick-cand="${esc(r.id)}">
            <td title="${esc(r.path)}">${esc(r.label.slice(0, 34))}</td>
            <td><span class="badge ${r.is_ood ? "badge-warn" : "badge-accent"}">${esc(r.suite)}</span></td>
            <td><strong>${fmtNum(r.e2e_score, 4)}</strong></td>
            <td class="${(r.delta_bps || 0) >= 0 ? "pos" : "neg"}">${dStr}</td>
            <td>${fmtPct(m.ev_f1_20ms)}</td>
            <td>${fmtPct(m.matched_note_kind_acc)}</td>
            <td>${fmtPct(m.matched_hold_f1)}</td>
            <td>${fmtPct(m.matched_jump_f1)}</td>
            <td class="${r.guardrails_pass ? "pos" : "neg"}">${r.guardrails_pass ? "PASS" : "FAIL"}</td>
          </tr>`;
        }).join("")
      : `<tr><td colspan="9" style="text-align:center;color:var(--muted)">No reports in this suite</td></tr>`);

    // MetaStacker OOF table
    const metas = state.meta_reports || [];
    setHtmlIfChanged(document.getElementById("metaReportsBody"), metas.length
      ? metas.map(m => `<tr>
          <td title="${esc(m.name)}">${esc(m.name.slice(0, 34))}</td>
          <td>${m.best_epoch != null ? esc(m.best_epoch) : "--"}</td>
          <td><strong>${fmtNum(m.oof_nll, 5)}</strong></td>
          <td class="${typeof m.delta_nll === "number" && m.delta_nll <= 0 ? "pos" : "neg"}">${typeof m.delta_nll === "number" ? `${(m.delta_nll * 10000).toFixed(1)}b` : "--"}</td>
          <td>${fmtPct(m.top1)}</td>
          <td>${fmtPct(m.hold_acc)}</td>
        </tr>`).join("")
      : `<tr><td colspan="6" style="text-align:center;color:var(--muted)">No MetaStacker OOF reports found</td></tr>`);

    ui.ensureDiffLoaded();
  }

  function renderDiffData(diff, ui) {
    const barsEl = document.getElementById("metricDeltaBars");
    const bodyEl = document.getElementById("songDiffBody");
    if (!diff) {
      barsEl.innerHTML = `<div class="mono" style="color:var(--muted)">Select two E2E JSON reports to inspect metric and per-song deltas</div>`;
      bodyEl.innerHTML = "";
      document.getElementById("songDiffCounts").textContent = "--";
      return;
    }

    const s = diff.summary || {};
    document.getElementById("diffSummaryLine").textContent =
      `${diff.baseline.label} → ${diff.candidate.label} · E2E ${s.e2e_delta_bps >= 0 ? "+" : ""}${s.e2e_delta_bps} bps · ${s.matched_songs} matched songs (${s.wins} wins / ${s.losses} losses)`;

    barsEl.innerHTML = (diff.metric_deltas || []).map(d => {
      let deltaTxt = "";
      if (d.unit === "bps") deltaTxt = `${d.delta_display >= 0 ? "+" : ""}${d.delta_display.toFixed(1)} bps`;
      else if (d.unit === "int") deltaTxt = `${d.delta >= 0 ? "+" : ""}${Math.round(d.delta)}`;
      else if (d.unit === "sec") deltaTxt = `${d.delta >= 0 ? "+" : ""}${d.delta.toFixed(2)}s`;
      else deltaTxt = `${d.delta >= 0 ? "+" : ""}${d.delta.toFixed(3)}`;

      const mag = d.unit === "bps" ? Math.min(50, Math.abs(d.delta_display) / 2.5) : Math.min(50, Math.abs(d.delta) * 150);
      const leftPct = d.delta >= 0 ? 50 : Math.max(0, 50 - mag);
      const barCol = d.good ? "var(--good)" : "var(--bad)";
      return `<div class="delta-card">
        <div class="delta-top">
          <strong>${esc(d.label)}</strong>
          <span class="mono ${d.good ? "pos" : "neg"}">${esc(deltaTxt)}</span>
        </div>
        <div class="delta-vals mono"><span>${d.base.toFixed(4)}</span><span>→ ${d.cand.toFixed(4)}</span></div>
        <div class="delta-bar-track">
          <div class="delta-bar-mid"></div>
          <div class="delta-bar-fill" style="left:${leftPct.toFixed(1)}%;width:${Math.max(2, mag).toFixed(1)}%;background:${barCol}"></div>
        </div>
      </div>`;
    }).join("");

    const sq = (ui.songSearch || "").toLowerCase();
    let songs = (diff.per_song_diffs || []).filter(r => !sq || r.song_key.toLowerCase().includes(sq));
    if (ui.songSort === "gain") songs = songs.slice().sort((a, b) => b.delta_bps - a.delta_bps);
    else if (ui.songSort === "worst") songs = songs.slice().sort((a, b) => a.cand_e2e - b.cand_e2e);
    else songs = songs.slice().sort((a, b) => a.delta_bps - b.delta_bps);

    document.getElementById("songDiffCounts").textContent = `${songs.length} songs shown · click any row for breakdown`;
    bodyEl.innerHTML = songs.length
      ? songs.map(r => {
          const open = ui.expandedSongKey === r.song_key;
          let detailRow = "";
          if (open) {
            const keys = Object.keys(r.cand_metrics || {});
            const chips = keys.map(k => {
              const bv = r.base_metrics ? r.base_metrics[k] : null;
              const cv = r.cand_metrics[k];
              return `<span class="badge badge-muted">${esc(k)}: ${bv != null ? esc(bv) : "--"} → ${esc(cv)}</span>`;
            }).join(" ");
            detailRow = `<tr class="song-detail-row"><td colspan="5"><div style="display:flex;flex-wrap:wrap;gap:6px">${chips}</div></td></tr>`;
          }
          return `<tr class="clickable" data-song-key="${esc(r.song_key)}">
            <td>${esc(r.song_key)}</td>
            <td>${r.base_e2e.toFixed(4)}</td>
            <td><strong>${r.cand_e2e.toFixed(4)}</strong></td>
            <td class="${r.delta_bps >= 0 ? "pos" : "neg"}">${r.delta_bps >= 0 ? "+" : ""}${r.delta_bps.toFixed(1)}</td>
            <td>${esc(r.driver)}</td>
          </tr>${detailRow}`;
        }).join("")
      : `<tr><td colspan="5" style="text-align:center;color:var(--muted)">No matching per-song entries in both reports</td></tr>`;
  }

  global.DashViews = {
    esc,
    badgeClassForStatus,
    renderHeader,
    renderOverview,
    renderTrainingCurves,
    renderSwarmView,
    renderE2EView,
    renderDiffData,
  };
})(window);
