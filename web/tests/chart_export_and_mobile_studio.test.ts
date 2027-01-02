import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import {
  isExportCancelledError,
  runCustomExportZip,
} from "../src/components/chart/chartConstants";
import ChartPreviewer from "../src/components/chart/ChartPreviewer";
import { ChartTransportRail } from "../src/components/chart/ChartTransportRail";
import { MobilePreviewOptionsPopover } from "../src/components/chart/MobilePreviewOptionsPopover";
import StudioWidget from "../src/components/StudioWidget";

const MINIMAL_SM = `#TITLE:Offset Test;
#ARTIST:Test;
#OFFSET:0.000;
#BPMS:0.000=120.000;
#NOTES:
     dance-single:
     :
     Hard:
     5:
     0,0,0,0,0:
0000
0000
0000
0000
,
1000
0100
0010
0001
;`;


describe("onExportZip custom export routing", () => {
  it("detects share/export cancellation errors cleanly", () => {
    const abortErr = new Error("User aborted");
    abortErr.name = "AbortError";
    expect(isExportCancelledError(abortErr)).toBe(true);
    expect(isExportCancelledError(new Error("Share canceled"))).toBe(true);
    expect(isExportCancelledError(new Error("Export cancelled by user"))).toBe(
      true,
    );
    expect(isExportCancelledError({ code: "ERR_CANCELED" })).toBe(true);
    expect(isExportCancelledError("Share canceled")).toBe(true);
    expect(isExportCancelledError(new Error("Disk full"))).toBe(false);
    expect(isExportCancelledError(null)).toBe(false);
  });

  it("toggles busy state, guards re-entrancy, suppresses cancellation, and toasts real errors", async () => {
    let busy = false;
    const busyTransitions: boolean[] = [];
    const toasts: string[] = [];
    const exportSpy = vi.fn(async () => {});

    const ok = await runCustomExportZip(exportSpy, {
      isBusy: () => busy,
      setBusy: (next) => {
        busy = next;
        busyTransitions.push(next);
      },
      onErrorToast: (msg) => toasts.push(msg),
    });
    expect(ok).toBe(true);
    expect(exportSpy).toHaveBeenCalledTimes(1);
    expect(busyTransitions).toEqual([true, false]);
    expect(toasts).toEqual([]);

    // Re-entrant call while busy is ignored
    busy = true;
    const skipped = await runCustomExportZip(exportSpy, {
      isBusy: () => busy,
      setBusy: (next) => {
        busy = next;
      },
      onErrorToast: (msg) => toasts.push(msg),
    });
    expect(skipped).toBe(false);
    expect(exportSpy).toHaveBeenCalledTimes(1);
    busy = false;

    // Cancellation rejects silently without an error toast
    const cancelledOk = await runCustomExportZip(
      async () => {
        throw new Error("Share canceled");
      },
      {
        isBusy: () => busy,
        setBusy: (next) => {
          busy = next;
        },
        onErrorToast: (msg) => toasts.push(msg),
      },
    );
    expect(cancelledOk).toBe(false);
    expect(busy).toBe(false);
    expect(toasts).toEqual([]);

    // Real failure surfaces a toast and resets busy state
    const failedOk = await runCustomExportZip(
      async () => {
        throw new Error("Storage permission denied");
      },
      {
        isBusy: () => busy,
        setBusy: (next) => {
          busy = next;
        },
        onErrorToast: (msg) => toasts.push(msg),
      },
    );
    expect(failedOk).toBe(false);
    expect(busy).toBe(false);
    expect(toasts).toEqual(["Storage permission denied"]);

    // Non-Error rejection uses fallback message
    const unknownOk = await runCustomExportZip(
      async () => {
        throw 42;
      },
      {
        isBusy: () => busy,
        setBusy: (next) => {
          busy = next;
        },
        onErrorToast: (msg) => toasts.push(msg),
      },
    );
    expect(unknownOk).toBe(false);
    expect(busy).toBe(false);
    expect(toasts).toEqual([
      "Storage permission denied",
      "Could not export chart.",
    ]);
  });

  it("passes onExportZip prop through ChartPreviewer SSR cleanly", () => {
    const html = renderToStaticMarkup(
      createElement(ChartPreviewer, {
        title: "Export Test",
        smText: MINIMAL_SM,
        audioUrl: "https://example.com/audio.mp3",
        audioFilename: "audio.mp3",
        onExportZip: async () => {},
      }),
    );
    expect(html).toContain("Export Chart");
  });

  it("simplifies <640px mobile web StudioWidget to 1 header row + single options menu + calm canvas + sole 48px bottom Play CTA while preserving Desktop & Studio", () => {
    const sample = {
      id: "demo",
      title: "Cyberpunk Moonlight",
      genre: "Synthwave",
      bpm: 120,
      durationSec: 48,
      audioUrl: "/samples/demo.mp3",
      smUrl: "/samples/demo.sm",
      license: "CC0",
    };
    const webHtml = renderToStaticMarkup(
      createElement(StudioWidget, {
        samples: [sample],
        initialSmBySample: { demo: MINIMAL_SM },
      }),
    );
    // Single mobile header options+export button alongside Song + Upload
    expect(webHtml).toContain('aria-label="Chart options and export"');
    expect(webHtml).toContain("sm:hidden w-11 h-11 min-h-[44px]");
    // ChartControlsBar is hidden on <640px mobile web (zero stacked mobile Watch|Play or Difficulty+Up/Down rows)
    expect(webHtml).toContain('class="hidden sm:block"');
    // Floating mobile canvas speed stepper is absent on mobile web homepage
    expect(webHtml).not.toContain("h-[38px]");
    // Quiet canvas difficulty readout is visible on mobile without needing a toolbar row
    expect(webHtml).toContain("Hard");
    expect(webHtml).toContain("Lv 5");
    // Bottom Export Chart button is removed on StudioWidget and replaced by sole 48px Play CTA
    expect(webHtml).not.toContain("Export Chart");
    expect(webHtml).toContain("sm:hidden btn-accent w-full h-12");
    // Strictly ONE visible btn-accent CTA per breakpoint in the active studio panel
    // (excluding the hidden upload tab's Choose file button): desktop Watch (hidden sm:flex) + mobile Play (sm:hidden)
    const studioPanelHtml = webHtml.split('<div class="hidden">')[0];
    expect((studioPanelHtml.match(/\bbtn-accent\b/g) ?? []).length).toBe(2);
    expect(studioPanelHtml).toContain("hidden sm:flex items-center justify-center");
    expect((studioPanelHtml.match(/sm:hidden btn-accent\b/g) ?? []).length).toBe(1);

    // MobilePreviewOptionsPopover consolidates Difficulty, Speed, Direction, and Export (.zip)
    const closedHtml = renderToStaticMarkup(
      createElement(MobilePreviewOptionsPopover, {
        open: false,
        id: "opts-test",
        charts: [
          { difficulty: "Easy", meter: 3 },
          { difficulty: "Hard", meter: 5 },
        ],
        activeDifficulty: "Hard",
        speed: 1.0,
        scrollDirection: "up",
        downloading: false,
        onClose: () => {},
        onSelectDifficulty: () => {},
        onStepSpeed: () => {},
        onSetDirection: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(closedHtml).toBe("");

    const openHtml = renderToStaticMarkup(
      createElement(MobilePreviewOptionsPopover, {
        open: true,
        id: "opts-test",
        charts: [
          { difficulty: "Easy", meter: 3 },
          { difficulty: "Hard", meter: 5 },
        ],
        activeDifficulty: "Hard",
        speed: 1.25,
        scrollDirection: "down",
        downloading: false,
        onClose: () => {},
        onSelectDifficulty: () => {},
        onStepSpeed: () => {},
        onSetDirection: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(openHtml).toContain('id="opts-test"');
    expect(openHtml).toContain("Hard");
    expect(openHtml).toContain("Lv 5");
    expect(openHtml).toContain("Speed");
    expect(openHtml).toContain("1.25x");
    expect(openHtml).toContain("Direction");
    expect(openHtml).toContain("Up");
    expect(openHtml).toContain("Down");
    expect(openHtml).toContain("Export (.zip)");
    expect(openHtml).toContain("w-[180px]");
    expect(openHtml).toContain("min-h-[44px] h-11 rounded-md");
    expect(openHtml).toContain("top-[66px]");

    // ChartTransportRail keeps hideDesktopExport and hideMobileExport strictly orthogonal
    const transportDesktopOnlyExportHtml = renderToStaticMarkup(
      createElement(ChartTransportRail, {
        mode: "watch",
        isPlaying: false,
        isMuted: true,
        volume: 0.5,
        volumeAdjustable: true,
        currentTime: 0,
        totalSec: 48,
        downloading: false,
        hideDesktopExport: false,
        hideMobileExport: true,
        onTogglePlayback: () => {},
        onSeek: () => {},
        onToggleMute: () => {},
        onVolumeChange: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(transportDesktopOnlyExportHtml).toContain("hidden sm:inline-flex");
    expect(transportDesktopOnlyExportHtml).toContain("Export Chart");
    const seekTag = transportDesktopOnlyExportHtml.match(
      /<input\b[^>]*aria-label="Song playback position"[^>]*>/,
    )?.[0];
    expect(seekTag).toBeDefined();
    expect(seekTag).toContain('aria-valuetext="0:00 of 0:48"');
    const unmuteBtnTag = transportDesktopOnlyExportHtml.match(
      /<button\b[^>]*aria-label="Unmute audio"[^>]*>/,
    )?.[0];
    expect(unmuteBtnTag).toBeDefined();
    expect(unmuteBtnTag).not.toContain("aria-pressed");

    // ChartTransportRail guards NaN/+Infinity in Play mode and marks busy Export Chart cleanly
    const transportNanAndBusyHtml = renderToStaticMarkup(
      createElement(ChartTransportRail, {
        mode: "play",
        isPlaying: true,
        isMuted: false,
        volume: Number.NaN,
        volumeAdjustable: true,
        currentTime: Number.NaN,
        totalSec: Number.POSITIVE_INFINITY,
        downloading: true,
        hideDesktopExport: false,
        hideMobileExport: false,
        onTogglePlayback: () => {},
        onSeek: () => {},
        onToggleMute: () => {},
        onVolumeChange: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(transportNanAndBusyHtml).not.toContain("NaN");
    expect(transportNanAndBusyHtml).not.toContain("Infinity");
    const progressTag = transportNanAndBusyHtml.match(
      /<div\b[^>]*role="progressbar"[^>]*>/,
    )?.[0];
    expect(progressTag).toBeDefined();
    expect(progressTag).toContain('aria-valuemin="0"');
    expect(progressTag).toContain('aria-valuemax="1"');
    expect(progressTag).toContain('aria-valuenow="0"');
    expect(progressTag).toContain('aria-valuetext="0:00 of 0:00"');
    const muteBtnTag = transportNanAndBusyHtml.match(
      /<button\b[^>]*aria-label="Mute audio"[^>]*>/,
    )?.[0];
    expect(muteBtnTag).toBeDefined();
    expect(muteBtnTag).not.toContain("aria-pressed");
    const volNanTag = transportNanAndBusyHtml.match(
      /<input\b[^>]*aria-label="Audio volume"[^>]*>/,
    )?.[0];
    expect(volNanTag).toBeDefined();
    expect(volNanTag).toContain('aria-valuetext="100%"');
    const exportBusyMatch = transportNanAndBusyHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Exporting…(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(exportBusyMatch).not.toBeNull();
    expect(exportBusyMatch![0]).toContain('disabled=""');
    expect(exportBusyMatch![0]).toContain('aria-busy="true"');
    expect(exportBusyMatch![0]).toContain("disabled:cursor-not-allowed");

    // Watch mode clamps negative/-Infinity total & volume to 0 and caps currentTime <= totalSec
    const transportWatchNegInfHtml = renderToStaticMarkup(
      createElement(ChartTransportRail, {
        mode: "watch",
        isPlaying: false,
        isMuted: false,
        volume: Number.NEGATIVE_INFINITY,
        volumeAdjustable: true,
        currentTime: 5,
        totalSec: Number.NEGATIVE_INFINITY,
        downloading: false,
        hideDesktopExport: true,
        hideMobileExport: true,
        onTogglePlayback: () => {},
        onSeek: () => {},
        onToggleMute: () => {},
        onVolumeChange: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(transportWatchNegInfHtml).not.toContain("NaN");
    expect(transportWatchNegInfHtml).not.toContain("Infinity");
    const negSeekTag = transportWatchNegInfHtml.match(
      /<input\b[^>]*aria-label="Song playback position"[^>]*>/,
    )?.[0];
    expect(negSeekTag).toContain('max="1"');
    expect(negSeekTag).toContain('aria-valuetext="0:00 of 0:00"');
    const negVolTag = transportWatchNegInfHtml.match(
      /<input\b[^>]*aria-label="Audio volume"[^>]*>/,
    )?.[0];
    expect(negVolTag).toContain('aria-valuetext="0%"');

    const transportWatchOverHtml = renderToStaticMarkup(
      createElement(ChartTransportRail, {
        mode: "watch",
        isPlaying: false,
        isMuted: false,
        volume: 1.8,
        volumeAdjustable: true,
        currentTime: 50,
        totalSec: 48,
        downloading: false,
        hideDesktopExport: true,
        hideMobileExport: true,
        onTogglePlayback: () => {},
        onSeek: () => {},
        onToggleMute: () => {},
        onVolumeChange: () => {},
        onDownloadZip: () => {},
      }),
    );
    const overSeekTag = transportWatchOverHtml.match(
      /<input\b[^>]*aria-label="Song playback position"[^>]*>/,
    )?.[0];
    expect(overSeekTag).toContain('max="48"');
    expect(overSeekTag).toContain('aria-valuetext="0:48 of 0:48"');
    const overVolTag = transportWatchOverHtml.match(
      /<input\b[^>]*aria-label="Audio volume"[^>]*>/,
    )?.[0];
    expect(overVolTag).toContain('aria-valuetext="100%"');

    // ChartTransportRail supports sole 48px Play CTA with hideMobileExport while preserving standalone Export
    const transportWebHtml = renderToStaticMarkup(
      createElement(ChartTransportRail, {
        mode: "watch",
        isPlaying: false,
        isMuted: true,
        volume: 0.5,
        volumeAdjustable: true,
        currentTime: 0,
        totalSec: 48,
        downloading: false,
        hideDesktopExport: true,
        hideMobileExport: true,
        onMobilePlay: () => {},
        onTogglePlayback: () => {},
        onSeek: () => {},
        onToggleMute: () => {},
        onVolumeChange: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(transportWebHtml).toContain("sm:hidden btn-accent w-full h-12");
    expect(transportWebHtml).not.toContain("Export Chart");

    // Desktop Studio (inlineLayout="studio") preserves ChartControlsBar & floating narrow fallback unchanged
    const studioHtml = renderToStaticMarkup(
      createElement(ChartPreviewer, {
        title: "Studio Stage",
        smText: MINIMAL_SM,
        audioUrl: "https://example.com/audio.mp3",
        audioFilename: "audio.mp3",
        inlineLayout: "studio",
        hideDesktopExport: true,
      }),
    );
    expect(studioHtml).not.toContain('class="hidden sm:block"');
    expect(studioHtml).not.toContain("sm:hidden btn-accent w-full h-12");
  });
});
