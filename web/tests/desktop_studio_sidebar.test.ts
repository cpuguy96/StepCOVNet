import { Fragment, createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  clearRecentCharts,
  isNativeDialogOpen,
  pickAudioFileNative,
  pickFolderNative,
  removeRecentChart,
  setApiToken,
} from "../desktop/api";
import { HardwareMenu } from "../desktop/components/HardwareMenu";
import { QueueView } from "../desktop/components/QueueView";
import { RecentChartsMenu } from "../desktop/components/RecentChartsMenu";
import {
  StudioView,
  isStudioGenerateDirty,
  resolveSidebarPrimaryCtaOwnership,
  resolveTrackCoverUrl,
} from "../desktop/components/StudioView";
import {
  applyPolishToTrack,
  applyRecentTrackInspection,
  isPrunedChartError,
  resolvePostInspectionTrack,
} from "../desktop/DesktopApp";
import { ALL_DIFFICULTIES, DEFAULT_PREFS } from "../desktop/types";

describe("Desktop Studio sidebar, Recent charts, HardwareMenu, and native dialogs", () => {
  afterEach(() => {
    setApiToken(null);
    vi.restoreAllMocks();
  });

  it("omits duplicate format line when track artist is empty and styles Track Change as a button", () => {
    const html = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: null,
        track: {
          audio_path: "/tmp/Zombie Maker.ogg",
          filename: "Zombie Maker.ogg",
          title: "Zombie Maker",
          artist: "",
          subtitle: "",
          genre: "",
          duration_sec: 194,
          sample_rate: 44100,
          channels: 2,
          format: "ogg",
          audio_media_id: "m1",
          audio_url: "/api/media/a1",
          cover_media_id: "",
          cover_url: "",
        },
        outputDir: "",
        bpmOverride: null,
        recent: [],
        activeChart: null,
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    const asideHtml = html.slice(0, html.indexOf("</aside>"));
    expect((asideHtml.match(/\bOGG\b/g) ?? []).length).toBe(1);
    expect(asideHtml).toContain("OGG · 3:14");
    expect(asideHtml).toMatch(
      /<button[^>]*h-7 px-2 rounded-lg border border-transparent bg-transparent[^>]*>Change<\/button>/,
    );
  });

  it("renders 2-pane Desktop Studio Chart|Generate sidebar on ready with single-CTA discipline and no bottom footer", () => {
    const baseline = {
      runMode: "offline" as const,
      preset: "fast" as const,
      difficulties: [...ALL_DIFFICULTIES],
      bpmOverride: null,
    };
    expect(isStudioGenerateDirty(baseline, { ...baseline })).toBe(false);
    expect(
      isStudioGenerateDirty(baseline, { ...baseline, preset: "champion" }),
    ).toBe(true);
    expect(
      isStudioGenerateDirty(baseline, { ...baseline, difficulties: ["Hard"] }),
    ).toBe(true);
    expect(
      isStudioGenerateDirty(baseline, { ...baseline, bpmOverride: 140 }),
    ).toBe(true);
    expect(
      isStudioGenerateDirty(
        { ...baseline, runMode: "online" },
        { ...baseline, runMode: "online", preset: "champion" },
      ),
    ).toBe(false);

    // Sidebar only owns #2563EB primary CTA when dirty on Generate tab AND stage is not paused/results
    expect(resolveSidebarPrimaryCtaOwnership(true, "chart", true, "before")).toBe(false);
    expect(resolveSidebarPrimaryCtaOwnership(true, "generate", false, "before")).toBe(false);
    expect(resolveSidebarPrimaryCtaOwnership(true, "generate", true, "before")).toBe(true);
    expect(resolveSidebarPrimaryCtaOwnership(true, "generate", true, "playing")).toBe(true);
    expect(resolveSidebarPrimaryCtaOwnership(true, "generate", true, "paused")).toBe(false);
    expect(resolveSidebarPrimaryCtaOwnership(true, "generate", true, "results")).toBe(false);

    const readyChart = {
      id: "chart-ready",
      title: "Midnight Run",
      artist: "Studio Artist",
      subtitle: "",
      genre: "",
      credit: "StepCOVNet",
      bpm: 155,
      offset_sec: 0,
      sample_start_sec: 20,
      sample_length_sec: 15,
      preset: "fast",
      saved: false,
      sm_path: "/tmp/song/song.sm",
      sm_text: `#TITLE:Midnight Run;\n#BPMS:0.000=155.000;\n#NOTES:\n dance-single:\n :\n Challenge:\n 9:\n 0,0,0,0,0:\n1000\n0100\n0010\n0001\n;`,
      audio_path: "/tmp/song/song.mp3",
      audio_url: "/api/media/a1",
      cover_url: "",
      banner_url: "",
      bg_url: "",
      output_dir: "",
      song_dir: "/tmp/song",
      created_at: "2026-12-29T00:00:00Z",
      difficulties: [
        {
          name: "Challenge" as const,
          meter: 9,
          steps: 229,
          taps: 202,
          jumps: 12,
          holds: 15,
          rolls: 0,
          peak_nps: 5.8,
          validity_errors: 0,
          radar: { stream: 0.6, voltage: 0.5, air: 0.3, freeze: 0.2, chaos: 0.4 },
        },
      ],
      playability_errors: 0,
    };

    const readyChartTabHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: null,
        track: null,
        outputDir: "",
        bpmOverride: null,
        recent: [],
        activeChart: readyChart,
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    expect(readyChartTabHtml).toContain(">Chart<");
    expect(readyChartTabHtml).toContain(">Generate<");
    expect(readyChartTabHtml).toContain("Groove Radar");
    expect(readyChartTabHtml).toContain("0 errors");
    expect(readyChartTabHtml).toContain("Save…");
    expect(readyChartTabHtml).toContain("Edit Info");
    expect(readyChartTabHtml).not.toContain('data-chart-footer="true"');
    // Save button uses cyan-outlined elevated style so Play [Space] stays sole #2563EB CTA
    expect(readyChartTabHtml).toContain("border-[#38BDF8]/65 bg-[#38BDF8]/12");

    const readyGenTabHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: null,
        track: null,
        outputDir: "",
        bpmOverride: null,
        recent: [],
        activeChart: readyChart,
        activeJob: null,
        polishBusy: false,
        initialSidebarTab: "generate",
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    expect(readyGenTabHtml).toContain("Difficulties to build");
    expect(readyGenTabHtml).toContain(">Regenerate<");
  });

  it("supports Recent charts dismissal, clearing, and left-rail quick switcher when a track is loaded", async () => {
    setApiToken("tok-rec");
    try {
      const fetchSpy = vi
        .spyOn(globalThis, "fetch")
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ ok: true, removed: true }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        )
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ ok: true, removed: 2 }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      const rmRes = await removeRecentChart("chart 1");
      expect(rmRes.removed).toBe(true);
      expect(fetchSpy).toHaveBeenNthCalledWith(
        1,
        "/api/recent/chart%201/remove",
        expect.objectContaining({ method: "POST" }),
      );
      const clrRes = await clearRecentCharts();
      expect(clrRes.removed).toBe(2);
      expect(fetchSpy).toHaveBeenNthCalledWith(
        2,
        "/api/recent/clear",
        expect.objectContaining({ method: "POST" }),
      );
    } finally {
      setApiToken(null);
      vi.restoreAllMocks();
    }

    const recentFixtures = [
      {
        id: "r1",
        title: "Alpha Track",
        artist: "Artist A",
        subtitle: "",
        bpm: 140,
        offset_sec: 0,
        sm_path: "/tmp/a.sm",
        sm_text: "",
        song_dir: "/tmp/a",
        output_dir: "/tmp",
        audio_path: "/tmp/a.ogg",
        audio_url: "/api/media/a",
        cover_url: "",
        banner_url: "",
        bg_url: "",
        preset: "fast",
        saved: true,
        difficulties: [],
        created_at: "2026-12-27T00:00:01Z",
      },
      {
        id: "r2",
        title: "Beta Track",
        artist: "Artist B",
        subtitle: "",
        bpm: 175,
        offset_sec: 0,
        sm_path: "/tmp/b.sm",
        sm_text: "",
        song_dir: "/tmp/b",
        output_dir: "/tmp",
        audio_path: "/tmp/b.ogg",
        audio_url: "/api/media/b",
        cover_url: "",
        banner_url: "",
        bg_url: "",
        preset: "champion",
        saved: false,
        difficulties: [],
        created_at: "2026-12-27T00:00:02Z",
      },
    ];

    // RecentChartsMenu renders toggle + open popover with active highlight, Unsaved pill
    // for temporary previews, dismiss, and clear.
    const menuHtml = renderToStaticMarkup(
      createElement(RecentChartsMenu, {
        open: true,
        recent: recentFixtures,
        activeChartId: "r1",
        disabled: false,
        onToggle: () => {},
        onClose: () => {},
        onSelect: () => {},
        onRemove: () => {},
        onClear: () => {},
      }),
    );
    expect(menuHtml).toContain('aria-label="Recent charts"');
    const recentTriggerTag = menuHtml.match(/<button\b[^>]*aria-haspopup="dialog"[^>]*>/)?.[0] ?? "";
    const recentControlsId = recentTriggerTag.match(/aria-controls="([^"]+)"/)?.[1];
    expect(recentControlsId, "Open RecentChartsMenu trigger missing aria-controls").toBeTruthy();
    const escRecentId = recentControlsId!.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    expect(menuHtml.match(new RegExp(`\\sid="${escRecentId}"`, "g"))).toHaveLength(1);
    const recentDialogTag =
      menuHtml.match(
        new RegExp(`<div\\b(?=[^>]*\\bid="${escRecentId}")(?=[^>]*\\brole="dialog")[^>]*>`),
      )?.[0] ?? "";
    expect(recentDialogTag, "Missing open RecentChartsMenu dialog").toBeTruthy();
    expect(recentDialogTag).not.toContain('aria-label="Recent charts"');
    const recentHeadingId = recentDialogTag.match(/aria-labelledby="([^"]+)"/)?.[1];
    expect(recentHeadingId, "Open RecentChartsMenu dialog missing aria-labelledby").toBeTruthy();
    const escRecentHeadingId = recentHeadingId!.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    expect(menuHtml.match(new RegExp(`\\sid="${escRecentHeadingId}"`, "g"))).toHaveLength(1);
    expect(menuHtml).toMatch(
      new RegExp(`<h2\\b[^>]*id="${escRecentHeadingId}"[^>]*>Recent Charts \\(2\\)</h2>`),
    );
    expect(menuHtml).toContain("Alpha Track");
    expect(menuHtml).toContain("Beta Track");
    expect((menuHtml.match(/>Unsaved</g) ?? []).length).toBe(1);
    expect(menuHtml).toContain('aria-label="Remove Alpha Track from recent"');
    expect(menuHtml).toMatch(/<button\b[^>]*aria-label="Clear recent charts"[^>]*>Clear<\/button>/);

    const dualRecentHtml = renderToStaticMarkup(
      createElement(
        Fragment,
        null,
        createElement(RecentChartsMenu, {
          open: true,
          recent: recentFixtures,
          activeChartId: "r1",
          disabled: false,
          onToggle: () => {},
          onClose: () => {},
          onSelect: () => {},
        }),
        createElement(RecentChartsMenu, {
          open: true,
          recent: recentFixtures,
          activeChartId: "r1",
          disabled: false,
          onToggle: () => {},
          onClose: () => {},
          onSelect: () => {},
        }),
      ),
    );
    const dualRecentIds = Array.from(
      dualRecentHtml.matchAll(/aria-controls="([^"]+)"/g),
      (m) => m[1],
    );
    expect(dualRecentIds).toHaveLength(2);
    expect(new Set(dualRecentIds).size).toBe(2);
    const dualRecentHeadingIds = Array.from(
      dualRecentHtml.matchAll(/aria-labelledby="([^"]+)"/g),
      (m) => m[1],
    );
    expect(dualRecentHeadingIds).toHaveLength(2);
    expect(new Set(dualRecentHeadingIds).size).toBe(2);

    const closedMenuHtml = renderToStaticMarkup(
      createElement(RecentChartsMenu, {
        open: false,
        recent: recentFixtures,
        activeChartId: "r1",
        disabled: true,
        onToggle: () => {},
        onClose: () => {},
        onSelect: () => {},
      }),
    );
    expect(closedMenuHtml).not.toContain("aria-controls=");
    const closedRecentTriggerTag =
      closedMenuHtml.match(/<button\b[^>]*aria-haspopup="dialog"[^>]*>/)?.[0] ?? "";
    expect(closedRecentTriggerTag).toContain('disabled=""');
    expect(closedRecentTriggerTag).toContain("disabled:cursor-not-allowed");
    expect(closedRecentTriggerTag).not.toContain("disabled:pointer-events-none");

    // Empty Studio stage shows inline Recent cards with per-card remove + Clear (no duplicate left-rail toggle).
    const emptyStudioHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: null,
        track: null,
        outputDir: "",
        bpmOverride: null,
        recent: recentFixtures,
        activeChart: null,
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onRemoveRecent: () => {},
        onClearRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    const emptyAside = emptyStudioHtml.slice(0, emptyStudioHtml.indexOf("</aside>"));
    expect(emptyAside).not.toContain('aria-label="Recent charts"');
    expect(emptyStudioHtml).toContain('aria-label="Remove Alpha Track from recent"');
    expect((emptyStudioHtml.match(/>Unsaved</g) ?? []).length).toBe(1);
    expect(emptyStudioHtml).toContain("Clear recent history (keeps all saved chart files on disk).");

    // Once a track is loaded, left-rail Track header exposes the Recent quick switcher next to Change.
    const loadedStudioHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: null,
        track: {
          audio_path: "/tmp/a.ogg",
          filename: "a.ogg",
          title: "Alpha Track",
          artist: "",
          subtitle: "",
          genre: "",
          duration_sec: 120,
          sample_rate: 44100,
          channels: 2,
          format: "ogg",
          audio_media_id: "m1",
          audio_url: "/api/media/a",
          cover_media_id: "",
          cover_url: "",
        },
        outputDir: "",
        bpmOverride: null,
        recent: recentFixtures,
        activeChart: null,
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onRemoveRecent: () => {},
        onClearRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    const loadedAside = loadedStudioHtml.slice(0, loadedStudioHtml.indexOf("</aside>"));
    expect(loadedAside).toContain('aria-label="Recent charts"');
    expect(loadedAside).toContain(">Change</button>");

    // Left-rail Track card falls back to activeChart.cover_url when track has no embedded art.
    const chartCoverStudioHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: null,
        track: {
          audio_path: "/tmp/sana.ogg",
          filename: "sana.ogg",
          title: "SANA MOLLETE NE ENTE",
          artist: "",
          subtitle: "",
          genre: "",
          duration_sec: 120,
          sample_rate: 44100,
          channels: 2,
          format: "ogg",
          audio_media_id: "m1",
          audio_url: "/api/media/a",
          cover_media_id: "",
          cover_url: "",
        },
        outputDir: "",
        bpmOverride: null,
        recent: recentFixtures,
        activeChart: {
          ...recentFixtures[0],
          title: "SANA MOLLETE NE ENTE",
          audio_path: "/tmp/sana.ogg",
          cover_url: "/api/media/sana-jacket",
        },
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onRemoveRecent: () => {},
        onClearRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    const chartCoverAside = chartCoverStudioHtml.slice(
      0,
      chartCoverStudioHtml.indexOf("</aside>"),
    );
    expect(chartCoverAside).toContain("/api/media/sana-jacket");

    // Completed Batch rows render keyboard-accessible Open affordance.
    const doneQueueHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: {
          status: "idle",
          pack_name: "StepCOVNet Pack",
          output_dir: "/tmp/out",
          items: [
            {
              id: "q-done",
              audio_path: "/tmp/sana.ogg",
              filename: "sana.ogg",
              title: "SANA MOLLETE NE ENTE",
              status: "done",
              progress: 1,
              stage: "export",
              message: "Done",
              error: null,
              chart_id: "r1",
              chart: recentFixtures[0],
            },
          ],
        },
        packName: "StepCOVNet Pack",
        outputDir: "/tmp/out",
        onPackNameChange: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onAddFiles: () => {},
        onAddFolder: () => {},
        onStart: () => {},
        onPause: () => {},
        onResume: () => {},
        onCancel: () => {},
        onRetryItem: () => {},
        onRemoveItem: () => {},
        onClear: () => {},
        onOpenChart: () => {},
        onDropPaths: () => {},
      }),
    );
    expect(doneQueueHtml).not.toContain('role="button"');
    expect(doneQueueHtml).toContain('aria-label="Open SANA MOLLETE NE ENTE"');
    expect(doneQueueHtml).toContain(">Open</button>");
    expect(doneQueueHtml).toContain('aria-label="Remove SANA MOLLETE NE ENTE"');
  });

  it("shows Detecting placeholder in HardwareMenu while startup hardware probe is pending", () => {
    const probingHtml = renderToStaticMarkup(
      createElement(HardwareMenu, {
        open: true,
        models: {
          hardware: {
            device_type: "cpu",
            device_name: "Detecting…",
            cuda_available: false,
            mps_available: false,
            torch_version: "",
            force_cpu: false,
            probing: true,
          },
          session: { warm_preset: null, vram_mb: 0, loaded: false },
          disk: { app_root: "/app", models_bytes: 0, cache_bytes: 0 },
          mirror_url: null,
          presets: [],
        },
        settings: DEFAULT_PREFS.settings,
        acceleration: null,
        busy: false,
        onToggle: () => {},
        onClose: () => {},
        onUnload: () => {},
        onToggleForceCpu: () => {},
        onEnableGpu: () => {},
      }),
    );
    expect(probingHtml).toContain("Detecting…");
    expect(probingHtml).toContain("Detecting hardware…");
  });

  it("syncs left-rail Track metadata/cover across polish, clear_cover, and pruned 404 errors", () => {
    const baseTrack = {
      audio_path: "/music/source/sana.ogg",
      filename: "sana.ogg",
      title: "SANA MOLLETE NE ENTE",
      artist: "Orig Artist",
      subtitle: "",
      genre: "",
      duration_sec: 120,
      sample_rate: 44100,
      channels: 2,
      format: "ogg",
      audio_media_id: "m1",
      audio_url: "/api/media/a",
      cover_media_id: "c1",
      cover_url: "/api/media/orig-cover",
    };
    const copiedChart = {
      id: "c-gen",
      title: "Renamed Song",
      artist: "New Artist",
      subtitle: "",
      bpm: 140,
      offset_sec: 0,
      sm_path: "/previews/SANA/SANA.sm",
      song_dir: "/previews/SANA",
      output_dir: "/previews",
      audio_path: "/previews/SANA/sana.ogg",
      audio_url: "/api/media/copied-a",
      cover_url: "",
      banner_url: "",
      bg_url: "",
      sm_text: "#TITLE:Renamed Song;",
      difficulties: [],
      playability_errors: 0,
      preset: "default" as const,
      saved: false,
      created_at: "2026-12-28T00:00:00Z",
    };

    // After fresh Generate/Save, chart.audio_path points to the copied file inside song_dir,
    // yet handlePolish must still sync title/artist/cover and never resurrect a cleared cover.
    const cleared = applyPolishToTrack(baseTrack, copiedChart, {
      title: "Renamed Song",
      artist: "New Artist",
      clear_cover: true,
    });
    expect(cleared).not.toBeNull();
    expect(cleared?.title).toBe("Renamed Song");
    expect(cleared?.artist).toBe("New Artist");
    expect(cleared?.cover_url).toBe("");
    expect(resolveTrackCoverUrl("ready", copiedChart, baseTrack)).toBe("");

    // Single-.sm charts (no song_dir) keep track.cover_url fallback when chart has no jacket.
    expect(
      resolveTrackCoverUrl("ready", { ...copiedChart, song_dir: "" }, baseTrack),
    ).toBe("/api/media/orig-cover");
    // Before chart is ready, track.cover_url is shown.
    expect(resolveTrackCoverUrl("loaded", copiedChart, baseTrack)).toBe(
      "/api/media/orig-cover",
    );

    // Setting a new cover image replaces track.cover_url cleanly, and editing
    // non-cover fields on a folder chart with no jacket never leaks stale cur.cover_url.
    const noJacketTitleEdit = applyPolishToTrack(baseTrack, copiedChart, {
      title: "Renamed Song",
    });
    expect(noJacketTitleEdit?.cover_url).toBe("");
    const updatedCover = applyPolishToTrack(
      baseTrack,
      { ...copiedChart, cover_url: "/api/media/new-cover" },
      { cover_image_path: "/tmp/new.png" },
    );
    expect(updatedCover?.cover_url).toBe("/api/media/new-cover");
    expect(applyPolishToTrack(null, copiedChart, { title: "X" })).toBeNull();

    // Opening a recent folder chart respects cleared cover_url AND cleared artist: "".
    const syncedRecent = applyRecentTrackInspection(baseTrack, {
      ...copiedChart,
      artist: "",
    });
    expect(syncedRecent.title).toBe("Renamed Song");
    expect(syncedRecent.artist).toBe("");
    expect(syncedRecent.cover_url).toBe("");

    // Slow in-flight inspectTrack from handleOpenRecent merges against post-polish
    // activeChart so handlePolish neither cancels inspectTrack nor gets reverted.
    const postPolishChart = {
      ...copiedChart,
      title: "Polished While Inspecting",
      artist: "Fresh Artist",
      cover_url: "/api/media/polished-cover",
    };
    const mergedSlowInspect = resolvePostInspectionTrack(
      baseTrack,
      copiedChart,
      postPolishChart,
    );
    expect(mergedSlowInspect.title).toBe("Polished While Inspecting");
    expect(mergedSlowInspect.artist).toBe("Fresh Artist");
    expect(mergedSlowInspect.cover_url).toBe("/api/media/polished-cover");

    // Only 404 responses with body.pruned === true count as deleted-from-disk prunes.
    expect(isPrunedChartError(new ApiError(404, "Gone", { pruned: true }))).toBe(true);
    expect(isPrunedChartError(new ApiError(404, "Chart not found.", {}))).toBe(false);
    expect(isPrunedChartError(new ApiError(500, "Oops", { pruned: true }))).toBe(false);
    expect(isPrunedChartError(new Error("boom"))).toBe(false);
  });

  it("blocks concurrent native file/folder dialogs via single-flight guard", async () => {
    setApiToken("tok-dlg");
    let resolveFirst!: (res: Response) => void;
    const firstResponse = new Promise<Response>((resolve) => {
      resolveFirst = resolve;
    });
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockReturnValueOnce(firstResponse);
    try {
      expect(isNativeDialogOpen()).toBe(false);
      const firstCall = pickFolderNative("Save Chart To Folder");
      expect(isNativeDialogOpen()).toBe(true);

      // A second overlapping click must return null immediately without spawning a 2nd request.
      const secondCall = await pickAudioFileNative();
      expect(secondCall).toBeNull();
      expect(fetchSpy).toHaveBeenCalledTimes(1);

      resolveFirst(
        new Response(JSON.stringify({ path: "/songs/Pack" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
      expect(await firstCall).toBe("/songs/Pack");
      expect(isNativeDialogOpen()).toBe(false);
    } finally {
      setApiToken(null);
      vi.restoreAllMocks();
    }
  });

});
