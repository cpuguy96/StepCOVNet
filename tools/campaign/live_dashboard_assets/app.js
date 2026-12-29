/* Main controller for StepCOVNet Precision Telemetry v2 Mission Control */
(function (global) {
  "use strict";

  const ui = {
    state: null,
    activeView: "overview",
    pollMs: 5000,
    pollTimer: null,
    logTimer: null,
    lastFetchTs: 0,
    trajSuite: "auto",
    trajScale: "zoomed",
    msFilter: "ml",
    primaryRunId: "",
    urlRunQuery: "",
    overlayRunIds: [],
    curveMetric: "loss",
    curveXAxis: "epoch",
    expSearch: "",
    expStage: "all",
    expStatus: "all",
    boardSearch: "",
    scoreboardMode: "id",
    diffBaseId: "",
    diffCandId: "",
    diffCacheKey: "",
    lastRenderedDiffKey: "",
    diffData: null,
    songSearch: "",
    songSort: "reg",
    expandedSongKey: "",
    drawerMode: "",
    drawerRunId: "",
    drawerToken: 0,
    _filteredExperiments: [],

    updateAgo() {
      const el = document.getElementById("updatedAgo");
      if (!this.lastFetchTs) {
        el.textContent = "Connecting...";
        return;
      }
      const sec = Math.max(0, Math.round((Date.now() - this.lastFetchTs) / 1000));
      el.textContent = this.pollMs === 0 ? `Paused · updated ${sec}s ago` : `Updated ${sec}s ago`;
    },

    setView(view, opts) {
      const normalized = view === "diff" ? "e2e" : view;
      if (!["overview", "curves", "swarm", "e2e"].includes(normalized)) return;
      this.activeView = normalized;
      document.querySelectorAll(".tab-btn").forEach(btn => {
        const active = btn.dataset.view === normalized;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
      });
      document.querySelectorAll(".view-pane").forEach(pane => {
        pane.classList.toggle("active", pane.id === `view-${normalized}`);
      });
      if (!(opts && opts.skipUrl)) {
        this.syncUrlParams();
      }
      this.renderActiveView();
    },

    syncUrlParams() {
      try {
        const url = new URL(global.location.href);
        const tabName = this.activeView === "e2e" ? "diff" : this.activeView;
        url.searchParams.set("tab", tabName);
        const curTheme = document.documentElement.getAttribute("data-theme") || "dark";
        url.searchParams.set("theme", curTheme);
        global.history.replaceState(null, "", url.toString());
      } catch (_err) {
        // Ignore in restricted environments
      }
    },

    applyUrlRunQuery() {
      if (!this.urlRunQuery || !this.state) return;
      const needle = this.urlRunQuery.toLowerCase();
      const runs = this.state.training_runs || [];
      const match = runs.find(r =>
        String(r.run_name || "").toLowerCase().includes(needle)
        || String(r.id || "").toLowerCase().includes(needle)
      );
      if (match) {
        this.primaryRunId = match.id;
        this.urlRunQuery = "";
      }
    },

    renderActiveView() {
      if (!this.state) return;
      global.DashViews.renderHeader(this.state, this);
      if (this.activeView === "overview") global.DashViews.renderOverview(this.state, this);
      else if (this.activeView === "curves") global.DashViews.renderTrainingCurves(this.state, this);
      else if (this.activeView === "swarm") global.DashViews.renderSwarmView(this.state, this);
      else if (this.activeView === "e2e") global.DashViews.renderE2EView(this.state, this);
    },

    openDrawer(title, sub, bodyHtml, actionCfg) {
      this.drawerToken += 1;
      if (this.logTimer) {
        clearTimeout(this.logTimer);
        this.logTimer = null;
      }
      document.getElementById("drawerTitle").textContent = title;
      document.getElementById("drawerSub").textContent = sub || "";
      document.getElementById("drawerBody").innerHTML = bodyHtml;
      const actBtn = document.getElementById("drawerActionBtn");
      if (actionCfg && actionCfg.label) {
        actBtn.textContent = actionCfg.label;
        actBtn.onclick = actionCfg.onClick;
        actBtn.classList.remove("hidden");
      } else {
        actBtn.classList.add("hidden");
        actBtn.onclick = null;
      }
      document.getElementById("drawerBackdrop").classList.remove("hidden");
      document.getElementById("inspectorDrawer").classList.remove("hidden");
      return this.drawerToken;
    },

    closeDrawer() {
      this.drawerToken += 1;
      this.drawerMode = "";
      this.drawerRunId = "";
      if (this.logTimer) {
        clearTimeout(this.logTimer);
        this.logTimer = null;
      }
      document.getElementById("drawerBackdrop").classList.add("hidden");
      document.getElementById("inspectorDrawer").classList.add("hidden");
    },

    openStageDrawer(stageId) {
      const stg = ((this.state && this.state.pipeline_stages) || []).find(s => s.id === stageId);
      if (!stg) return;
      const esc = global.DashViews.esc;
      const runsHtml = (stg.runs || []).length
        ? stg.runs.map(r => `<div class="exp-row">
            <div class="exp-row-top">
              <span class="exp-title">${esc(r.run_name)}</span>
              <span class="badge ${global.DashViews.badgeClassForStatus(r.status)}">${esc(r.status)}</span>
            </div>
            <div class="exp-detail mono">${esc(r.source)} · best val ${r.best_val_loss != null ? r.best_val_loss.toFixed(5) : "--"} ${r.overtrain && r.overtrain.flag ? `· ${esc(r.overtrain.label)}` : ""}</div>
          </div>`).join("")
        : `<div class="mono" style="color:var(--muted)">No live or recent runs in this stage</div>`;
      const winsHtml = (stg.wins || []).map(w => `<div class="exp-row"><div class="exp-title">${esc(w.title)}</div><div class="exp-detail">${esc(w.detail)}</div></div>`).join("") || `<div class="mono" style="color:var(--muted)">None parsed</div>`;
      const falHtml = (stg.falsified || []).map(f => `<div class="exp-row"><div class="exp-title">${esc(f.title)}</div><div class="exp-detail">${esc(f.detail)}</div></div>`).join("") || `<div class="mono" style="color:var(--muted)">None parsed</div>`;
      this.drawerMode = "stage";
      this.openDrawer(
        stg.title,
        `${stg.status} · ${stg.run_count} runs · ${stg.win_count} verified laws · ${stg.falsified_count} falsified`,
        `<div><h3 class="panel-title" style="margin-bottom:6px">Live &amp; Recent Runs</h3><div style="display:flex;flex-direction:column;gap:6px">${runsHtml}</div></div>
         <div><h3 class="panel-title" style="margin-bottom:6px">Verified Findings</h3><div style="display:flex;flex-direction:column;gap:6px">${winsHtml}</div></div>
         <div><h3 class="panel-title" style="margin-bottom:6px">Falsified / Do Not Repeat</h3><div style="display:flex;flex-direction:column;gap:6px">${falHtml}</div></div>`
      );
    },

    openWorkerDrawer(name) {
      const m = ((this.state && this.state.swarm && this.state.swarm.members) || {})[name];
      if (!m) return;
      const esc = global.DashViews.esc;
      const posts = ((this.state.swarm && this.state.swarm.messages) || [])
        .filter(msg => msg.agent === name)
        .slice(-8)
        .reverse();
      const postsHtml = posts.length
        ? posts.map(p => `<div class="board-row"><div class="mono" style="font-weight:700">#${esc(p.seq)} · ${esc(p.category)}</div><div class="exp-detail">${esc(p.summary)}</div></div>`).join("")
        : `<div class="mono" style="color:var(--muted)">No recent board posts</div>`;
      this.drawerMode = "worker";
      this.openDrawer(
        name,
        `${m.state} · ${m.model_display_name || ""} · ctx ${Math.round(m.ctx_pct || 0)}% (${m.ctx_used || 0}/${m.ctx_limit || 0})`,
        `<div class="stat-box"><div class="stat-k">Active Assignment / Plan Task</div><div style="margin-top:4px">${esc(m.task || "Standing by")}</div></div>
         <div class="stat-box"><div class="stat-k">Workspace &amp; Burn</div><div class="mono" style="margin-top:4px;font-size:11.5px">mode=${esc(m.workspace_mode || "inherit")} · calls/h=${m.calls_per_hr != null ? m.calls_per_hr : "--"} · eq/h=${m.eq_per_hr != null ? (m.eq_per_hr / 1e6).toFixed(2) + "M" : "--"}</div></div>
         <div><h3 class="panel-title" style="margin-bottom:6px">Recent Posts</h3><div style="display:flex;flex-direction:column;gap:6px">${postsHtml}</div></div>`
      );
    },

    async openE2EDiffDrawer(report) {
      const esc = global.DashViews.esc;
      const baselines = (this.state && this.state.e2e && this.state.e2e.baselines_by_suite) || {};
      const baseId = report.baseline_id || baselines[report.suite] || report.id;
      this.drawerMode = "e2e";
      const token = this.openDrawer(
        report.label,
        `Loading E2E diff vs ${baseId}...`,
        `<div class="mono" style="color:var(--muted)">Fetching /api/diff...</div>`,
        {
          label: "Open in Diff Inspector",
          onClick: () => {
            this.diffBaseId = baseId;
            this.diffCandId = report.id;
            this.diffCacheKey = "";
            this.lastRenderedDiffKey = "";
            this.closeDrawer();
            this.setView("e2e");
          },
        }
      );
      try {
        const res = await fetch(`/api/diff?base=${encodeURIComponent(baseId)}&cand=${encodeURIComponent(report.id)}`, { cache: "no-store" });
        if (token !== this.drawerToken) return;
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const diff = await res.json();
        if (token !== this.drawerToken) return;
        const bars = (diff.metric_deltas || []).slice(0, 10).map(d =>
          `<div class="exp-row-top mono" style="padding:4px 0;border-bottom:1px solid var(--border)">
            <span>${esc(d.label)}</span>
            <span>${d.base.toFixed(4)} → <strong>${d.cand.toFixed(4)}</strong> <span class="${d.good ? "pos" : "neg"}">(${d.unit === "bps" ? `${d.delta_display >= 0 ? "+" : ""}${d.delta_display.toFixed(1)}b` : d.delta.toFixed(3)})</span></span>
          </div>`
        ).join("");
        const worst = (diff.per_song_diffs || []).slice(0, 6).map(s =>
          `<div class="exp-row-top mono" style="padding:3px 0"><span>${esc(s.song_key.slice(0, 38))}</span><span class="${s.delta_bps >= 0 ? "pos" : "neg"}">${s.delta_bps >= 0 ? "+" : ""}${s.delta_bps.toFixed(1)}b · ${esc(s.driver)}</span></div>`
        ).join("") || `<div class="mono" style="color:var(--muted)">No per_song breakdown in report</div>`;
        document.getElementById("drawerSub").textContent = `${diff.baseline.label} → ${diff.candidate.label} · ${diff.summary.matched_songs} songs`;
        document.getElementById("drawerBody").innerHTML = `<div><h3 class="panel-title" style="margin-bottom:6px">Metric Deltas</h3>${bars}</div>
          <div><h3 class="panel-title" style="margin-bottom:6px">Biggest Song Regressions</h3>${worst}</div>`;
      } catch (err) {
        if (token !== this.drawerToken) return;
        document.getElementById("drawerBody").innerHTML = `<div class="neg mono">Failed to load diff: ${esc(err.message)}</div>`;
      }
    },

    async openLogDrawer(runId) {
      if (!runId) return;
      if (this.logTimer) {
        clearTimeout(this.logTimer);
        this.logTimer = null;
      }
      this.drawerMode = "log";
      this.drawerRunId = runId;
      const token = this.openDrawer(`Live Log · ${runId}`, "Streaming tail (120 lines)...", `<pre class="log-terminal" id="logTerminalPre">Loading...</pre>`);
      await this.pollLogOnce(token);
    },

    async pollLogOnce(token) {
      if (token !== this.drawerToken || this.drawerMode !== "log" || !this.drawerRunId) return;
      const runId = this.drawerRunId;
      try {
        const res = await fetch(`/api/log?id=${encodeURIComponent(runId)}&lines=120`, { cache: "no-store" });
        if (token !== this.drawerToken) return;
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (token !== this.drawerToken) return;
        const pre = document.getElementById("logTerminalPre");
        if (pre && this.drawerRunId === runId) {
          const atBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
          pre.textContent = (data.lines || []).join("\n") || "(empty log)";
          if (atBottom) pre.scrollTop = pre.scrollHeight;
          document.getElementById("drawerSub").textContent = `${data.source || runId} · ${data.lines.length} lines`;
        }
      } catch (err) {
        if (token !== this.drawerToken) return;
        const pre = document.getElementById("logTerminalPre");
        if (pre) pre.textContent = `Log unavailable: ${err.message}`;
      }
      if (token === this.drawerToken && this.drawerMode === "log" && this.drawerRunId === runId) {
        this.logTimer = setTimeout(() => this.pollLogOnce(token), 3000);
      }
    },

    async ensureDiffLoaded() {
      if (!this.diffBaseId || !this.diffCandId) {
        if (this.lastRenderedDiffKey !== "__empty__") {
          this.lastRenderedDiffKey = "__empty__";
          global.DashViews.renderDiffData(null, this);
        }
        return;
      }
      const key = `${this.diffBaseId}||${this.diffCandId}`;
      if (key === this.diffCacheKey) {
        if (this.diffData && this.lastRenderedDiffKey !== key) {
          this.lastRenderedDiffKey = key;
          global.DashViews.renderDiffData(this.diffData, this);
        }
        return;
      }
      this.diffCacheKey = key;
      try {
        const res = await fetch(`/api/diff?base=${encodeURIComponent(this.diffBaseId)}&cand=${encodeURIComponent(this.diffCandId)}`, { cache: "no-store" });
        if (key !== this.diffCacheKey) return;
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (key !== this.diffCacheKey) return;
        this.diffData = data;
        this.lastRenderedDiffKey = key;
        global.DashViews.renderDiffData(this.diffData, this);
      } catch (_err) {
        if (key !== this.diffCacheKey) return;
        this.diffData = null;
        this.lastRenderedDiffKey = "";
        global.DashViews.renderDiffData(null, this);
      }
    },

    scheduleNextPoll() {
      if (this.pollTimer) {
        clearTimeout(this.pollTimer);
        this.pollTimer = null;
      }
      if (this.pollMs > 0) {
        this.pollTimer = setTimeout(() => this.fetchState(), this.pollMs);
      }
    },

    async fetchState() {
      const dot = document.getElementById("liveDot");
      try {
        const res = await fetch("/api/state", { cache: "no-store" });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        this.state = await res.json();
        this.lastFetchTs = Date.now();
        this.applyUrlRunQuery();
        dot.className = this.pollMs === 0 ? "live-dot paused" : "live-dot";
        this.renderActiveView();
      } catch (_err) {
        dot.className = "live-dot err";
        document.getElementById("updatedAgo").textContent = "Reconnecting...";
      } finally {
        this.scheduleNextPoll();
      }
    },
  };

  function bindEvents() {
    document.querySelectorAll(".tab-btn").forEach(btn => {
      btn.addEventListener("click", () => ui.setView(btn.dataset.view));
    });

    document.getElementById("pollSelect").addEventListener("change", ev => {
      ui.pollMs = Number(ev.target.value);
      document.getElementById("liveDot").className = ui.pollMs === 0 ? "live-dot paused" : "live-dot";
      ui.updateAgo();
      ui.scheduleNextPoll();
    });

    document.getElementById("reprobeBtn").addEventListener("click", async () => {
      const btn = document.getElementById("reprobeBtn");
      btn.textContent = "Probing...";
      try {
        await fetch("/api/probe", { method: "POST" });
      } finally {
        setTimeout(() => {
          btn.textContent = "Re-probe Colab";
          ui.fetchState();
        }, 1200);
      }
    });

    const params = new URLSearchParams(global.location.search);
    const urlTheme = params.get("theme");
    const themeBtn = document.getElementById("themeBtn");
    const savedTheme = (urlTheme === "light" || urlTheme === "dark")
      ? urlTheme
      : (localStorage.getItem("stepcovnet_dash_theme") || "dark");
    document.documentElement.setAttribute("data-theme", savedTheme);
    themeBtn.textContent = savedTheme === "dark" ? "Light" : "Dark";
    themeBtn.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      const nxt = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", nxt);
      localStorage.setItem("stepcovnet_dash_theme", nxt);
      themeBtn.textContent = nxt === "dark" ? "Light" : "Dark";
      ui.syncUrlParams();
      ui.renderActiveView();
    });

    const urlRun = params.get("run");
    if (urlRun) ui.urlRunQuery = urlRun;
    const urlTab = params.get("tab");
    if (urlTab) ui.setView(urlTab, { skipUrl: true });

    // Overview controls
    document.getElementById("trajSuiteSelect").addEventListener("change", ev => {
      ui.trajSuite = ev.target.value;
      ui.renderActiveView();
    });
    document.getElementById("trajScaleSeg").addEventListener("click", ev => {
      const btn = ev.target.closest("[data-scale]");
      if (!btn) return;
      ui.trajScale = btn.dataset.scale;
      document.querySelectorAll("#trajScaleSeg .seg-btn").forEach(b => b.classList.toggle("active", b === btn));
      ui.renderActiveView();
    });
    document.getElementById("milestoneFilterSeg").addEventListener("click", ev => {
      const btn = ev.target.closest("[data-msfilter]");
      if (!btn) return;
      ui.msFilter = btn.dataset.msfilter;
      document.querySelectorAll("#milestoneFilterSeg .seg-btn").forEach(b => b.classList.toggle("active", b === btn));
      ui.renderActiveView();
    });

    // Curves controls
    document.getElementById("curveRunSelect").addEventListener("change", ev => {
      ui.primaryRunId = ev.target.value;
      ui.renderActiveView();
    });
    document.getElementById("curveMetricSelect").addEventListener("change", ev => {
      ui.curveMetric = ev.target.value;
      ui.renderActiveView();
    });
    document.getElementById("curveAxisSeg").addEventListener("click", ev => {
      const btn = ev.target.closest("[data-xaxis]");
      if (!btn) return;
      ui.curveXAxis = btn.dataset.xaxis;
      document.querySelectorAll("#curveAxisSeg .seg-btn").forEach(b => b.classList.toggle("active", b === btn));
      ui.renderActiveView();
    });
    document.getElementById("openRunLogBtn").addEventListener("click", () => ui.openLogDrawer(ui.primaryRunId));

    // Swarm & Experiments filters
    document.getElementById("expSearch").addEventListener("input", ev => {
      ui.expSearch = ev.target.value;
      ui.renderActiveView();
    });
    document.getElementById("expStageFilter").addEventListener("change", ev => {
      ui.expStage = ev.target.value;
      ui.renderActiveView();
    });
    document.getElementById("expStatusFilter").addEventListener("change", ev => {
      ui.expStatus = ev.target.value;
      ui.renderActiveView();
    });
    document.getElementById("boardSearch").addEventListener("input", ev => {
      ui.boardSearch = ev.target.value;
      ui.renderActiveView();
    });

    // E2E controls
    document.getElementById("diffBaseSelect").addEventListener("change", ev => {
      ui.diffBaseId = ev.target.value;
      const allReports = (ui.state && ui.state.e2e && ui.state.e2e.reports) || [];
      const newBase = allReports.find(r => r.id === ui.diffBaseId);
      const curCand = allReports.find(r => r.id === ui.diffCandId);
      if (newBase && (!curCand || curCand.suite !== newBase.suite || curCand.id === newBase.id)) {
        const sameSuite = allReports.filter(r => r.id !== newBase.id && r.suite === newBase.suite);
        if (sameSuite.length) {
          const best = sameSuite.reduce((a, b) => (b.e2e_score > a.e2e_score ? b : a), sameSuite[0]);
          ui.diffCandId = best.id;
          const candSel = document.getElementById("diffCandSelect");
          if (candSel) candSel.value = best.id;
        }
      }
      ui.diffCacheKey = "";
      ui.lastRenderedDiffKey = "";
      ui.ensureDiffLoaded();
    });
    document.getElementById("diffCandSelect").addEventListener("change", ev => {
      ui.diffCandId = ev.target.value;
      ui.diffCacheKey = "";
      ui.ensureDiffLoaded();
    });
    document.getElementById("songSearch").addEventListener("input", ev => {
      ui.songSearch = ev.target.value;
      global.DashViews.renderDiffData(ui.diffData, ui);
    });
    document.getElementById("songSortSelect").addEventListener("change", ev => {
      ui.songSort = ev.target.value;
      global.DashViews.renderDiffData(ui.diffData, ui);
    });
    document.getElementById("scoreboardSuiteSeg").addEventListener("click", ev => {
      const btn = ev.target.closest("[data-sb]");
      if (!btn) return;
      ui.scoreboardMode = btn.dataset.sb;
      document.querySelectorAll("#scoreboardSuiteSeg .seg-btn").forEach(b => b.classList.toggle("active", b === btn));
      ui.renderActiveView();
    });

    // Delegated clicks across dynamic panels
    document.getElementById("mainContent").addEventListener("click", ev => {
      const logBtn = ev.target.closest("[data-open-log]");
      if (logBtn) { ui.openLogDrawer(logBtn.dataset.openLog); return; }

      const curveBtn = ev.target.closest("[data-open-curve]");
      if (curveBtn) { ui.primaryRunId = curveBtn.dataset.openCurve; ui.setView("curves"); return; }

      const pickRun = ev.target.closest("[data-pick-run]");
      if (pickRun) { ui.primaryRunId = pickRun.dataset.pickRun; ui.renderActiveView(); return; }

      const stageBtn = ev.target.closest("[data-stage-id]");
      if (stageBtn) { ui.openStageDrawer(stageBtn.dataset.stageId); return; }

      const memberEl = ev.target.closest("[data-member]");
      if (memberEl) { ui.openWorkerDrawer(memberEl.dataset.member); return; }

      const expEl = ev.target.closest("[data-exp-idx]");
      if (expEl) {
        const item = ui._filteredExperiments[Number(expEl.dataset.expIdx)];
        if (item) {
          const esc = global.DashViews.esc;
          ui.openDrawer(item.title, `${item.source} · ${item.stage} · ${item.status}`, `<div class="stat-box">${esc(item.detail)}</div>`);
        }
        return;
      }

      const candRow = ev.target.closest("[data-pick-cand]");
      if (candRow) {
        ui.diffCandId = candRow.dataset.pickCand;
        ui.diffCacheKey = "";
        ui.renderActiveView();
        return;
      }

      const songRow = ev.target.closest("[data-song-key]");
      if (songRow) {
        const k = songRow.dataset.songKey;
        ui.expandedSongKey = ui.expandedSongKey === k ? "" : k;
        global.DashViews.renderDiffData(ui.diffData, ui);
      }
    });

    document.getElementById("overlayBar").addEventListener("change", ev => {
      const cb = ev.target.closest("[data-overlay-id]");
      if (!cb) return;
      const id = cb.dataset.overlayId;
      if (cb.checked) {
        if (!ui.overlayRunIds.includes(id)) ui.overlayRunIds = [...ui.overlayRunIds, id].slice(-3);
      } else {
        ui.overlayRunIds = ui.overlayRunIds.filter(x => x !== id);
      }
      ui.renderActiveView();
    });

    document.getElementById("drawerCloseBtn").addEventListener("click", () => ui.closeDrawer());
    document.getElementById("drawerBackdrop").addEventListener("click", () => ui.closeDrawer());

    document.addEventListener("keydown", ev => {
      if (ev.target && ["INPUT", "SELECT", "TEXTAREA"].includes(ev.target.tagName)) return;
      if (ev.key === "Escape") ui.closeDrawer();
      else if (ev.key === "1") ui.setView("overview");
      else if (ev.key === "2") ui.setView("curves");
      else if (ev.key === "3") ui.setView("swarm");
      else if (ev.key === "4") ui.setView("e2e");
      else if (ev.key === "r" || ev.key === "R") ui.fetchState();
    });

    global.addEventListener("resize", () => ui.renderActiveView());
  }

  bindEvents();
  ui.fetchState();
  setInterval(() => ui.updateAgo(), 1000);
})(window);
