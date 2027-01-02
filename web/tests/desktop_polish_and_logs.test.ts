import { Fragment, createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ChartControlsBar } from "../src/components/chart/ChartControlsBar";
import {
  ConsoleLogsDrawer,
  filterConsoleEntries,
  formatLogTimestamp,
} from "../desktop/components/ConsoleLogsDrawer";
import {
  EditChartArtworkSection,
  EMPTY_ART,
} from "../desktop/components/EditChartArtworkSection";
import { EditChartModal, resolveInitialOffsetMs } from "../desktop/components/EditChartModal";
import { QuickPolish } from "../desktop/components/QuickPolish";
import { WaveformPlayer } from "../desktop/components/WaveformPlayer";

describe("Desktop ConsoleLogsDrawer, QuickPolish, and EditChartModal", () => {
  it("renders ConsoleLogsDrawer filters, copy/clear controls, and timestamp formatting", () => {
    const sampleEntries = [
      { seq: 1, ts: 1700000000, stream: "system", level: "info" as const, text: "Studio ready" },
      { seq: 2, ts: 1700000005, stream: "stderr", level: "warning" as const, text: "Slow cache warning" },
      { seq: 3, ts: 1700000010, stream: "stderr", level: "error" as const, text: "Traceback: failed" },
    ];
    expect(filterConsoleEntries(sampleEntries, "all", "")).toHaveLength(3);
    expect(filterConsoleEntries(sampleEntries, "warnings", "")).toHaveLength(2);
    expect(filterConsoleEntries(sampleEntries, "errors", "")).toHaveLength(1);
    expect(filterConsoleEntries(sampleEntries, "all", "cache")).toHaveLength(1);
    expect(formatLogTimestamp(0)).toBe("--:--:--");
    expect(formatLogTimestamp(1700000000)).toMatch(/^\d{2}:\d{2}:\d{2}$/);

    const drawerHtml = renderToStaticMarkup(
      createElement(ConsoleLogsDrawer, {
        open: true,
        entries: sampleEntries,
        onClose: () => {},
        onClear: () => {},
        onCopySuccess: () => {},
      }),
    );
    expect(drawerHtml).toContain('role="region"');
    expect(drawerHtml).toContain('aria-label="Console logs"');
    expect(drawerHtml).toContain("Studio ready");
    expect(drawerHtml).toContain("Traceback: failed");
    expect(drawerHtml).toContain(">Copy<");
    expect(drawerHtml).toContain(">Clear<");
    const copyBtnMatch = drawerHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?>Copy<(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(copyBtnMatch, "Missing Copy button in ConsoleLogsDrawer").not.toBeNull();
    expect(copyBtnMatch![0]).not.toMatch(/\baria-live=/);
    expect(copyBtnMatch![0]).not.toMatch(/\brole="(?:status|alert|log)"/);
    expect(drawerHtml).toMatch(
      /<span\b(?=[^>]*\bclass="(?:[^"]*\s)?sr-only(?:\s[^"]*)?")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*><\/span>/,
    );
  });

  it("renders QuickPolish with inline offset edit, Edit Info modal, and full metadata/artwork slots", () => {
    const chartFixture = {
      id: "c1",
      title: "Zombie Maker",
      artist: "Demo",
      subtitle: "Remix",
      genre: "Electronic",
      credit: "StepCOVNet",
      bpm: 140,
      offset_sec: 0.015,
      sample_start_sec: 30,
      sample_length_sec: 15,
      preset: "fast",
      saved: false,
      sm_path: "/tmp/song/song.sm",
      sm_text: "",
      audio_path: "/tmp/song/song.ogg",
      audio_url: "/api/media/a1",
      cover_url: "/api/media/cov1",
      banner_url: "/api/media/ban1",
      bg_url: "/api/media/bg1",
      output_dir: "",
      song_dir: "/tmp/song",
      created_at: "2026-12-27T00:00:00Z",
      difficulties: [],
      playability_errors: 0,
    };
    const html = renderToStaticMarkup(
      createElement(QuickPolish, {
        chart: chartFixture,
        busy: false,
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerate: () => {},
      }),
    );
    expect(html).toContain(">Edit Info<");
    expect(html).not.toContain(">Edit<");
    // Sync lives solely inside Edit Chart Info modal (never duplicated outside).
    expect(html).not.toContain(">Sync<");
    expect(html).toContain("Save playable song folder");
    expect(html).toContain("Export a shareable .zip archive");
    expect(html).toContain("Generate a fresh chart for this track.");
    expect(html).not.toContain("aria-busy=");
    expect(html).not.toContain("disabled:pointer-events-none");

    const busyQuickHtml = renderToStaticMarkup(
      createElement(QuickPolish, {
        chart: chartFixture,
        busy: true,
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerate: () => {},
      }),
    );
    const saveQuickBtn = busyQuickHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?>Save…<(?:(?!<\/button>)[\s\S])*?<\/button>/,
    )?.[0] ?? "";
    expect(saveQuickBtn).toContain('disabled=""');
    expect(saveQuickBtn).toContain('aria-busy="true"');
    expect(saveQuickBtn).toContain("disabled:cursor-not-allowed");
    const editInfoQuickBtn = busyQuickHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?>Edit Info<(?:(?!<\/button>)[\s\S])*?<\/button>/,
    )?.[0] ?? "";
    expect(editInfoQuickBtn).toContain('disabled=""');
    expect(editInfoQuickBtn).toContain("disabled:cursor-not-allowed");

    const modalHtml = renderToStaticMarkup(
      createElement(EditChartModal, {
        open: true,
        chart: chartFixture,
        busy: false,
        onClose: () => {},
        onSave: async () => {},
      }),
    );
    expect(modalHtml).toContain('role="dialog"');
    const editDialogTag = modalHtml.match(/<div\b[^>]*role="dialog"[^>]*>/)?.[0] ?? "";
    const editTitleId = editDialogTag.match(/aria-labelledby="([^"]+)"/)?.[1];
    const editDescId = editDialogTag.match(/aria-describedby="([^"]+)"/)?.[1];
    expect(editTitleId, "EditChartModal dialog missing aria-labelledby").toBeTruthy();
    expect(editDescId, "EditChartModal dialog missing aria-describedby").toBeTruthy();
    expect(editTitleId).not.toBe(editDescId);
    expect(editDialogTag).not.toContain("aria-label=");
    const escTitleId = editTitleId!.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const escDescId = editDescId!.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    expect(modalHtml.match(new RegExp(`\\sid="${escTitleId}"`, "g"))).toHaveLength(1);
    expect(modalHtml.match(new RegExp(`\\sid="${escDescId}"`, "g"))).toHaveLength(1);
    expect(modalHtml).toMatch(new RegExp(`<h2\\b[^>]*id="${escTitleId}"[^>]*>Edit Chart Info</h2>`));
    expect(modalHtml).toMatch(new RegExp(`<p\\b[^>]*id="${escDescId}"[^>]*>`));
    expect(modalHtml).not.toMatch(/#ff6b84/i);
    expect(modalHtml).not.toContain("disabled:pointer-events-none");
    for (const artLabel of ["Remove Cover / Jacket", "Remove Banner", "Remove Background"]) {
      const removeArtBtn = modalHtml.match(
        new RegExp(`<button\\b[^>]*aria-label="${artLabel}"[^>]*>`),
      )?.[0] ?? "";
      expect(removeArtBtn, `Missing ${artLabel} button`).toContain("hover:text-[#FF8FA3]");
      expect(removeArtBtn, `${artLabel} missing disabled:cursor-not-allowed`).toContain(
        "disabled:cursor-not-allowed",
      );
    }
    expect(modalHtml).not.toContain("aria-busy=");
    expect(modalHtml).toMatch(/<form\b[^>]*\bnoValidate(?:="")?/i);
    expect(modalHtml).toContain('type="submit"');
    expect(modalHtml).not.toContain("#OFFSET");
    expect(modalHtml).toContain('aria-label="Chart genre"');
    for (const sectionHeading of ["Song Metadata", "Timing &amp; Song Preview", "Artwork"]) {
      const m = modalHtml.match(
        new RegExp(`<h3\\b[^>]*id="([^"]+)"[^>]*>${sectionHeading}</h3>`),
      );
      expect(m, `Missing <h3 id="..."> for ${sectionHeading}`).not.toBeNull();
      expect(modalHtml).toContain(`aria-labelledby="${m![1]}"`);
    }
    for (const slotLabel of ["Cover / Jacket", "Banner", "Background"]) {
      expect(modalHtml).toContain(`aria-label="Change ${slotLabel}"`);
    }

    // Direct EditChartArtworkSection SSR check for Choose + WCAG 2.5.3 Undo labels
    const artSectionHtml = renderToStaticMarkup(
      createElement(EditChartArtworkSection, {
        hasSongDir: true,
        busy: false,
        onPickSlot: () => {},
        onResetSlot: () => {},
        artSlots: [
          {
            key: "cover",
            label: "Cover / Jacket",
            hint: "Square song-list jacket",
            dialogTitle: "Select Cover Image",
            currentUrl: null,
            state: EMPTY_ART,
            thumbClass: "w-11 h-11",
          },
          {
            key: "banner",
            label: "Banner",
            hint: "Wide song-wheel & header banner",
            dialogTitle: "Select Banner Image",
            currentUrl: "/api/media/b.png",
            state: { stagedPath: "/tmp/new-banner.png", previewUrl: null, cleared: false },
            thumbClass: "w-16 h-9",
          },
        ],
      }),
    );
    expect(artSectionHtml).toContain('aria-label="Choose Cover / Jacket"');
    expect(artSectionHtml).toContain('aria-label="Change Banner"');
    expect(artSectionHtml).toContain('aria-label="Undo Banner change"');
    expect(artSectionHtml).not.toContain('aria-label="Revert Banner"');

    // Dual-instance useId() uniqueness for EditChartModal (dialogs + 3 section headings each)
    const dualModalHtml = renderToStaticMarkup(
      createElement(
        Fragment,
        null,
        createElement(EditChartModal, {
          open: true,
          chart: chartFixture,
          busy: false,
          onClose: () => {},
          onSave: async () => {},
        }),
        createElement(EditChartModal, {
          open: true,
          chart: chartFixture,
          busy: false,
          onClose: () => {},
          onSave: async () => {},
        }),
      ),
    );
    const dualEditTitleIds = Array.from(
      dualModalHtml.matchAll(/<div\b[^>]*role="dialog"[^>]*aria-labelledby="([^"]+)"/g),
      (m) => m[1],
    );
    const dualEditDescIds = Array.from(
      dualModalHtml.matchAll(/<div\b[^>]*role="dialog"[^>]*aria-describedby="([^"]+)"/g),
      (m) => m[1],
    );
    const dualSectionIds = Array.from(
      dualModalHtml.matchAll(/<section\b[^>]*aria-labelledby="([^"]+)"/g),
      (m) => m[1],
    );
    const dualOffsetInputIds = Array.from(
      dualModalHtml.matchAll(/<label\b[^>]*for="([^"]+)"[^>]*>Offset \(ms\)<\/label>/g),
      (m) => m[1],
    );
    expect(dualEditTitleIds).toHaveLength(2);
    expect(new Set(dualEditTitleIds).size).toBe(2);
    expect(dualEditDescIds).toHaveLength(2);
    expect(new Set(dualEditDescIds).size).toBe(2);
    expect(dualSectionIds).toHaveLength(6);
    expect(new Set(dualSectionIds).size).toBe(6);
    expect(dualOffsetInputIds).toHaveLength(2);
    expect(new Set(dualOffsetInputIds).size).toBe(2);
    expect(new Set([...dualEditTitleIds, ...dualEditDescIds, ...dualSectionIds, ...dualOffsetInputIds]).size).toBe(12);

    // Busy saving state exposes aria-busy="true" on Save Changes and disables all inputs & controls
    const busyModalHtml = renderToStaticMarkup(
      createElement(EditChartModal, {
        open: true,
        chart: chartFixture,
        busy: true,
        onClose: () => {},
        onSave: async () => {},
      }),
    );
    const busySubmitBtn = busyModalHtml.match(
      /<button\b[^>]*type="submit"[^>]*>(?:(?!<\/button>)[\s\S])*?Saving…(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busySubmitBtn, "Missing busy Save Changes button").not.toBeNull();
    expect(busySubmitBtn![0]).toContain('disabled=""');
    expect(busySubmitBtn![0]).toContain('aria-busy="true"');
    const busyCloseBtn =
      busyModalHtml.match(/<button\b[^>]*aria-label="Close edit chart info"[^>]*>/)?.[0] ?? "";
    expect(busyCloseBtn).toContain('disabled=""');
    const busyCancelBtn =
      busyModalHtml.match(/<button\b[^>]*>\s*Cancel\s*<\/button>/)?.[0] ?? "";
    expect(busyCancelBtn).toContain('disabled=""');
    const busyChangeBtns = Array.from(
      busyModalHtml.matchAll(/<button\b[^>]*>\s*(?:Change|Choose)\s*<\/button>/g),
      (m) => m[0],
    );
    expect(busyChangeBtns).toHaveLength(3);
    for (const btn of busyChangeBtns) {
      expect(btn).toContain('disabled=""');
    }
    for (const artLabel of ["Remove Cover / Jacket", "Remove Banner", "Remove Background"]) {
      const btn =
        busyModalHtml.match(new RegExp(`<button\\b[^>]*aria-label="${artLabel}"[^>]*>`))?.[0] ?? "";
      expect(btn, `Busy ${artLabel} missing disabled`).toContain('disabled=""');
    }
    for (const stepperLabel of ["Decrease offset by 5 ms", "Increase offset by 5 ms"]) {
      const btn = busyModalHtml.match(
        new RegExp(`<button\\b[^>]*aria-label="${stepperLabel}"[^>]*>`),
      )?.[0] ?? "";
      expect(btn, `Busy ${stepperLabel} missing disabled`).toContain('disabled=""');
    }
    for (const inputLabel of [
      "Chart title",
      "Chart artist",
      "Chart subtitle",
      "Chart genre",
    ]) {
      const inp = busyModalHtml.match(
        new RegExp(`<input\\b[^>]*aria-label="${inputLabel}"[^>]*>`),
      )?.[0] ?? "";
      expect(inp, `Busy ${inputLabel} missing disabled`).toContain('disabled=""');
    }
    // Numeric inputs rely on visible <label> for WCAG 2.5.3 Label-in-Name (no overriding aria-label)
    const busyNumInputs = Array.from(
      busyModalHtml.matchAll(/<input\b[^>]*type="number"[^>]*>/g),
      (m) => m[0],
    );
    expect(busyNumInputs).toHaveLength(3);
    for (const inp of busyNumInputs) {
      expect(inp).toContain('disabled=""');
      expect(inp).not.toContain("aria-label=");
    }

    // WaveformPlayer: empty audioUrl disables Play & omits <audio>; duration=0 uses (unknown duration); no contradictory aria-pressed
    const emptyWaveHtml = renderToStaticMarkup(
      createElement(WaveformPlayer, {
        audioUrl: "",
        titleSeed: "Demo Track",
        durationHintSec: 0,
      }),
    );
    expect(emptyWaveHtml).not.toContain("<audio");
    expect(emptyWaveHtml).toContain('aria-label="Play preview"');
    expect(emptyWaveHtml).not.toContain("aria-pressed");
    expect(emptyWaveHtml).toContain("disabled");
    expect(emptyWaveHtml).toContain("0:00 (unknown duration)");

    const sweepWaveHtml = renderToStaticMarkup(
      createElement(WaveformPlayer, {
        audioUrl: "/api/media/song.mp3",
        titleSeed: "Demo Track",
        sweepProgress: 0.4,
        progressLabel: "Analyzing audio",
      }),
    );
    expect(sweepWaveHtml).not.toContain("<audio");
    expect(sweepWaveHtml).toContain('role="progressbar"');
    expect(modalHtml).not.toContain("Chart Credit");
    expect(modalHtml).not.toContain('aria-label="Chart credit"');
    // Numeric inputs rely on visible <label> for WCAG 2.5.3 Label-in-Name
    const offsetLabelMatch = modalHtml.match(
      /<label\b[^>]*for="([^"]+)"[^>]*>Offset \(ms\)<\/label>/,
    );
    expect(offsetLabelMatch, "Missing <label for> for Offset (ms)").not.toBeNull();
    expect(modalHtml).toMatch(
      new RegExp(`<input\\b[^>]*id="${offsetLabelMatch![1].replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"[^>]*type="number"`),
    );
    expect(modalHtml).toMatch(
      /<label\b[^>]*>\s*<span\b[^>]*>Preview Start \(s\)<\/span>\s*<input\b[^>]*type="number"[^>]*>\s*<\/label>/,
    );
    expect(modalHtml).toMatch(
      /<label\b[^>]*>\s*<span\b[^>]*>Preview Length \(s\)<\/span>\s*<input\b[^>]*type="number"[^>]*>\s*<\/label>/,
    );
    expect(modalHtml).not.toContain('aria-label="Timing offset in milliseconds"');
    expect(modalHtml).not.toContain('aria-label="Song preview start seconds"');
    expect(modalHtml).not.toContain('aria-label="Song preview length seconds"');
    expect(modalHtml).toContain("Cover / Jacket");
    expect(modalHtml).toContain("Banner");
    expect(modalHtml).toContain("Background");
    expect(modalHtml).toContain("/api/media/bg1");
    // Artwork rows stack actions below thumbnail+text on narrow viewports (<460px) and
    // clip titles cleanly so Banner/Background labels never collide with Change/Remove buttons.
    expect(modalHtml).toContain('data-art-slot="cover"');
    expect(modalHtml).toContain('data-art-slot="banner"');
    expect(modalHtml).toContain('data-art-slot="bg"');
    expect(modalHtml).toContain("flex-col min-[460px]:flex-row");
    expect(modalHtml).toContain("min-w-0 flex-1 overflow-hidden");
    expect(modalHtml).toContain("text-xs font-medium text-[#F8FAFC] truncate");
    expect(modalHtml).toContain('placeholder="0"');

    // Missing or non-finite offset_sec must resolve to 0 and render "0" instead of blank/NaN.
    expect(resolveInitialOffsetMs(undefined)).toBe(0);
    expect(resolveInitialOffsetMs(Number.NaN)).toBe(0);
    expect(resolveInitialOffsetMs(Number.POSITIVE_INFINITY)).toBe(0);
    expect(resolveInitialOffsetMs(Number.NEGATIVE_INFINITY)).toBe(0);
    expect(resolveInitialOffsetMs(-0.0154)).toBe(-15);

    for (const badOffset of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      const missingOffsetHtml = renderToStaticMarkup(
        createElement(EditChartModal, {
          open: true,
          chart: { ...chartFixture, offset_sec: badOffset },
          busy: false,
          onClose: () => {},
          onSave: async () => {},
        }),
      );
      expect(missingOffsetHtml).toContain('aria-modal="true"');
      const missingOffsetLabel = missingOffsetHtml.match(
        /<label\b[^>]*for="([^"]+)"[^>]*>Offset \(ms\)<\/label>/,
      );
      expect(missingOffsetLabel).not.toBeNull();
      expect(missingOffsetHtml).toContain(`id="${missingOffsetLabel![1]}"`);
      expect(missingOffsetHtml).toContain('value="0"');
      expect(missingOffsetHtml).not.toContain('value="NaN"');
      expect(missingOffsetHtml).not.toContain('value="Infinity"');
    }

    // ChartControlsBar keeps Exit full height clickable below sm: even when scroll toggle is omitted.
    const fullStageBarHtml = renderToStaticMarkup(
      createElement(ChartControlsBar, {
        charts: [],
        activeDifficulty: undefined,
        speed: 1.0,
        mode: "watch",
        isPlaying: false,
        inFullStage: true,
        currentTime: 0,
        onSelectDifficulty: () => {},
        onStepSpeed: () => {},
        onSelectWatchMode: () => {},
        onSelectPlayMode: () => {},
        onRestart: () => {},
        onExitFullStage: () => {},
      }),
    );
    expect(fullStageBarHtml).toContain('aria-label="Exit full height"');
    expect(fullStageBarHtml).toContain('class="flex items-center gap-1 shrink-0 sm:ml-auto"');
    expect(fullStageBarHtml).not.toContain('class="hidden sm:flex items-center gap-1 shrink-0 sm:ml-auto"');
    expect(fullStageBarHtml).not.toMatch(/aria-label="Exit full height"[^>]*class="[^"]*hidden sm:inline-flex/);
    expect(fullStageBarHtml).toContain("w-11 h-11 sm:w-8 sm:h-8");
  });

});
