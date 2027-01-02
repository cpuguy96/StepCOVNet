import fs from "node:fs";
import path from "node:path";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { AudioPreviewCard } from "../src/components/AudioPreviewCard";
import { BottomNav } from "../src/components/BottomNav";
import {
  OverlayLoadingFallback,
  TabLoadingFallback,
} from "../src/components/ChunkErrorBoundary";
import {
  GenerateScreen,
  clampPreviewTime,
  resolvePreviewAudioErrorMessage,
  stepPreviewTime,
} from "../src/screens/GenerateScreen";
import { LibraryScreen } from "../src/screens/LibraryScreen";
import { PlayAlongCountdownOverlay, PlayAlongHud } from "../src/screens/PlayAlongHud";
import { buildAutoplaySummary } from "../src/screens/playAlongHelpers";
import {
  PlayAlongScreen,
  RESUME_COUNTDOWN_SEC,
  START_COUNTDOWN_SEC,
  computeCountdownStep,
  shouldReleaseAudioOnUnmount,
} from "../src/screens/PlayAlongScreen";
import { PlayPauseOverlay } from "../src/screens/PlayPauseOverlay";
import { PlayResultsView } from "../src/screens/PlayResultsView";
import { SettingsScreen } from "../src/screens/SettingsScreen";
import { SongEditSheet } from "../src/screens/SongEditSheet";
import { SongPrepSheet } from "../src/screens/SongPrepSheet";
import {
  MAX_AUDIO_OFFSET_MS,
  MAX_SCROLL_SPEED,
  MIN_AUDIO_OFFSET_MS,
  MIN_SCROLL_SPEED,
} from "../src/services/settingsStore";
import type { LibrarySong } from "../src/types/song";

const MINI_SM = `#TITLE:Test Beat;
#OFFSET:0.025;
#BPMS:0.000=120.000;
#NOTES:
     dance-single:
     :
     Easy:
     3:
     0,0,0,0,0:
1000
0000
0100
0000
,
0010
0000
0001
0000
;
#NOTES:
     dance-single:
     :
     Hard:
     8:
     0,0,0,0,0:
1000
0100
0010
0001
,
2000
0000
3000
0001
;`;

const SAMPLE_SONGS: LibrarySong[] = [
  {
    id: "starter-1",
    title: "Cyberpunk Moonlight",
    subtitle: "Synthwave",
    bpm: 216,
    durationSec: 48,
    isStarter: true,
    audioUrl: "./samples/cyberpunk-moonlight.mp3",
    audioFilename: "cyberpunk-moonlight.mp3",
    bannerUrl: "./samples/cyberpunk-moonlight-banner.png",
    backgroundUrl: "./samples/cyberpunk-moonlight-bg.png",
    difficulties: [
      { difficulty: "Easy", meter: 4 },
      { difficulty: "Hard", meter: 9 },
    ],
    smText: MINI_SM,
    license: "CC BY 4.0 Sample Attribution",
  },
  {
    id: "user-1",
    title: "My Saved Track",
    subtitle: "Saved offline",
    bpm: 132,
    durationSec: 120,
    isStarter: false,
    audioUrl: "file:///song.mp3",
    audioFilename: "song.mp3",
    jacketUrl: "file:///songs/user-1/jacket.jpg",
    backgroundUrl: "file:///songs/user-1/background.png",
    bannerUrl: "file:///songs/user-1/banner.png",
    difficulties: [{ difficulty: "Medium", meter: 6 }],
    smText: MINI_SM,
  },
];

describe("mobile screen smoke renders", () => {
  it("renders BottomNav with 3 accessible tabs and pending indicator", () => {
    const html = renderToStaticMarkup(
      createElement(BottomNav, {
        activeTab: "library",
        hasPendingJob: true,
        onSelectTab: () => {},
      }),
    );
    expect(html).toContain("Library");
    expect(html).toContain("Add Song");
    expect(html).toContain("Settings");
    expect(html).toContain('aria-current="page"');
    // Visual dot must be aria-hidden; accessible pending status lives in sr-only text inside the Add Song <button>.
    expect(html).not.toMatch(/<span\b[^>]*aria-label=/);
    const addSongBtnMatch = html.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Add Song(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(addSongBtnMatch, "Missing Add Song <button> in BottomNav").not.toBeNull();
    expect(addSongBtnMatch![0]).toContain(
      '<span aria-hidden="true" class="absolute -top-0.5 -right-1.5 w-2 h-2 rounded-full bg-[#38BDF8] ring-2 ring-[#080C14]"></span>',
    );
    expect(addSongBtnMatch![0]).toContain(
      '<span class="sr-only"> (Generation in progress)</span>',
    );

    // Without a pending job, neither visual dot nor sr-only indicator is rendered.
    const idleHtml = renderToStaticMarkup(
      createElement(BottomNav, {
        activeTab: "library",
        hasPendingJob: false,
        onSelectTab: () => {},
      }),
    );
    expect(idleHtml).not.toContain("Generation in progress");
    expect(idleHtml).not.toContain("bg-[#38BDF8]");

    // OverlayLoadingFallback renders a dedicated atomic role="status" with sr-only label (zero aria-busy suppression)
    // and keeps Cancel outside the live region without flashing initially.
    const loadingInitHtml = renderToStaticMarkup(
      createElement(OverlayLoadingFallback, {
        label: "Loading song info",
        onCancel: () => {},
      }),
    );
    const loadingStatusBlock =
      loadingInitHtml.match(/<div\b[^>]*role="status"[^>]*>[\s\S]*?<\/div>/)?.[0] ?? "";
    expect(loadingStatusBlock).toContain('aria-live="polite"');
    expect(loadingStatusBlock).toContain('aria-atomic="true"');
    expect(loadingStatusBlock).toContain('<span class="sr-only">Loading song info</span>');
    expect(loadingInitHtml).not.toContain("aria-busy=");
    expect(loadingInitHtml).not.toContain(">Cancel<");

    // When onCancel is omitted, even initialShowCancel: true must not render a dead Cancel button.
    const loadingNoCancelHtml = renderToStaticMarkup(
      createElement(OverlayLoadingFallback, {
        label: "Loading song info",
        initialShowCancel: true,
      }),
    );
    expect(loadingNoCancelHtml).not.toContain(">Cancel<");

    // When onCancel is provided and delayed reveal fires, Cancel renders outside role="status" as an accessible >=44px button.
    const loadingCancelHtml = renderToStaticMarkup(
      createElement(OverlayLoadingFallback, {
        label: "Loading song info",
        onCancel: () => {},
        initialShowCancel: true,
      }),
    );
    const loadingCancelStatusBlock =
      loadingCancelHtml.match(/<div\b[^>]*role="status"[^>]*>[\s\S]*?<\/div>/)?.[0] ?? "";
    expect(loadingCancelStatusBlock).not.toContain("<button");
    expect(loadingCancelHtml).toMatch(
      /<button\b[^>]*type="button"[^>]*min-h-\[44px\][^>]*focus-visible:ring-2[^>]*>Cancel<\/button>/,
    );

    const tabFallbackHtml = renderToStaticMarkup(createElement(TabLoadingFallback));
    expect(tabFallbackHtml).toContain('role="status"');
    expect(tabFallbackHtml).toContain('aria-live="polite"');
    expect(tabFallbackHtml).toContain('aria-atomic="true"');
    expect(tabFallbackHtml).toContain('<span class="sr-only">Loading view</span>');
    expect(tabFallbackHtml).not.toContain("aria-busy=");
  });

  it("renders LibraryScreen with filter pills, tap-anywhere rows, jacket priority, and personal best", () => {
    const html = renderToStaticMarkup(
      createElement(LibraryScreen, {
        songs: SAMPLE_SONGS,
        personalBests: {
          "starter-1::Hard": {
            bestAccuracy: 96.4,
            bestGrade: "S",
            bestMaxCombo: 120,
            updatedAt: 1,
          },
        },
        loading: false,
        onPlaySong: () => {},
        onEditSong: () => {},
        onGoToGenerate: () => {},
      }),
    );
    expect(html).toContain("My Songs");
    expect(html).toContain("Starters");
    expect(html).toContain("Starter Tracks");
    expect(html).toContain("My Saved Track");
    expect(html).toContain("Cyberpunk Moonlight");
    expect(html).toContain("Lv 4–9");
    expect(html).toContain("S 96%");
    expect(html).not.toMatch(/<span\b[^>]*aria-label(?:ledby)?=/);
    expect(html).toContain("Open Cyberpunk Moonlight");
    expect(html).toContain("Play Cyberpunk Moonlight");
    expect(html).toContain("More options for My Saved Track");
    // Square thumbnails prefer jacketUrl > backgroundUrl > bannerUrl and crop *-bg.png footer sliver
    expect(html).toContain('src="./samples/cyberpunk-moonlight-bg.png"');
    expect(html).toContain("scale-[1.28]");
    expect(html).not.toContain('src="./samples/cyberpunk-moonlight-banner.png"');
    expect(html).toContain('src="file:///songs/user-1/jacket.jpg"');
    expect(html).not.toContain('src="file:///songs/user-1/banner.png"');
    expect(html).not.toContain("pt-safe-top");

    const loadingHtml = renderToStaticMarkup(
      createElement(LibraryScreen, {
        songs: [],
        personalBests: {},
        loading: true,
        onPlaySong: () => {},
        onEditSong: () => {},
        onGoToGenerate: () => {},
      }),
    );
    const loadingDiv = loadingHtml.match(/<div\b[^>]*>Loading…<\/div>/)?.[0] ?? "";
    expect(loadingDiv, "Missing LibraryScreen Loading… status container").toBeTruthy();
    expect(loadingDiv).toContain('role="status"');
    expect(loadingDiv).toContain('aria-live="polite"');
    expect(loadingDiv).toContain('aria-atomic="true"');
    expect(loadingDiv).not.toContain("aria-busy=");
  });

  it("renders add-your-own-song prompt when there are zero saved user songs", () => {
    const html = renderToStaticMarkup(
      createElement(LibraryScreen, {
        songs: [SAMPLE_SONGS[0]],
        personalBests: {},
        loading: false,
        onPlaySong: () => {},
        onEditSong: () => {},
        onGoToGenerate: () => {},
      }),
    );
    expect(html).toContain("Add your own song");
    expect(html).toContain("My Songs");
  });

  it("renders SongPrepSheet with calm Ready Card, silent DifficultyStepper, Options summary, and Play", () => {
    const html = renderToStaticMarkup(
      createElement(SongPrepSheet, {
        song: SAMPLE_SONGS[1],
        personalBests: {
          "user-1::Hard": {
            bestAccuracy: 99.1,
            bestGrade: "S",
            bestMaxCombo: 210,
            updatedAt: 1,
          },
        },
        defaultScrollSpeed: 1.25,
        defaultScrollDirection: "down",
        onEditSong: () => {},
        onBack: () => {},
        onPlay: () => {},
      }),
    );
    expect(html).toContain("My Saved Track");
    expect(html).toContain("Edit My Saved Track");
    expect(html).toContain("Hard");
    expect(html).toContain("Lv 8");
    expect(html).toContain("6 notes");
    expect(html).toContain("Best S 99.1%");
    expect(html).toContain("Easier difficulty");
    expect(html).toContain("Harder difficulty");
    expect(html).toContain("Options");
    expect(html).toContain("1.25x");
    expect(html).toContain("Down");
    expect(html).toContain(">Play<");
    expect(html).toContain(">Back<");
    expect(html).toContain("border-white/[0.1] bg-[#0B0F17]/80");
    expect(html).not.toContain(">Library<");
    expect(html).toContain("absolute inset-0");
    expect(html).not.toContain("fixed inset-0");
    expect(html).not.toContain("Tap to choose");
    expect(html).not.toContain("uppercase");

    const autoplayPrepHtml = renderToStaticMarkup(
      createElement(SongPrepSheet, {
        song: SAMPLE_SONGS[1],
        personalBests: {},
        defaultScrollSpeed: 1.0,
        defaultScrollDirection: "down",
        initialAutoplay: true,
        onBack: () => {},
        onPlay: () => {},
      }),
    );
    expect(autoplayPrepHtml).toContain(">Autoplay<");
    expect(autoplayPrepHtml).not.toContain(">Watch<");
    expect(autoplayPrepHtml).not.toContain("Watch (Autoplay)");

    const easyPrepHtml = renderToStaticMarkup(
      createElement(SongPrepSheet, {
        song: SAMPLE_SONGS[1],
        personalBests: {},
        defaultScrollSpeed: 1.0,
        defaultScrollDirection: "down",
        initialDifficulty: "Easy",
        onBack: () => {},
        onPlay: () => {},
      }),
    );
    expect(easyPrepHtml).toContain("Easy");
    expect(easyPrepHtml).toContain("Lv 3");
    expect(easyPrepHtml).toContain("4 notes");
    expect(easyPrepHtml).toContain("Not played yet");

    // Starter track Export button reflects idle vs busy exporting state with element-scoped aria-busy, disabled, & cursor parity
    const starterExportIdle = renderToStaticMarkup(
      createElement(SongPrepSheet, {
        song: SAMPLE_SONGS[0],
        personalBests: {},
        defaultScrollSpeed: 1.0,
        defaultScrollDirection: "down",
        exporting: false,
        onExportSong: () => {},
        onBack: () => {},
        onPlay: () => {},
      }),
    );
    const idlePrepExportBtn = starterExportIdle.match(
      /<button\b[^>]*aria-label="Export Cyberpunk Moonlight as StepMania ZIP"[^>]*>(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(idlePrepExportBtn, "Missing idle SongPrepSheet Export button").not.toBeNull();
    expect(idlePrepExportBtn![0]).not.toContain("aria-busy=");
    expect(idlePrepExportBtn![0]).not.toContain('disabled=""');
    expect(idlePrepExportBtn![0]).toContain("disabled:cursor-not-allowed");

    const starterExportBusy = renderToStaticMarkup(
      createElement(SongPrepSheet, {
        song: SAMPLE_SONGS[0],
        personalBests: {},
        defaultScrollSpeed: 1.0,
        defaultScrollDirection: "down",
        exporting: true,
        onExportSong: () => {},
        onBack: () => {},
        onPlay: () => {},
      }),
    );
    const busyPrepExportBtn = starterExportBusy.match(
      /<button\b[^>]*aria-label="Exporting Cyberpunk Moonlight"[^>]*>(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busyPrepExportBtn, "Missing busy SongPrepSheet Export button").not.toBeNull();
    expect(busyPrepExportBtn![0]).toContain('disabled=""');
    expect(busyPrepExportBtn![0]).toContain('aria-busy="true"');
    expect(busyPrepExportBtn![0]).toContain("disabled:cursor-not-allowed");
    expect(busyPrepExportBtn![0]).toContain("Exporting…");
  });

  it("renders SongEditSheet for user song with cover picker, 16px inputs, offset tuner, and actions", () => {
    const html = renderToStaticMarkup(
      createElement(SongEditSheet, {
        song: SAMPLE_SONGS[1],
        personalBests: {
          "user-1::Medium": {
            bestAccuracy: 90,
            bestGrade: "A",
            bestMaxCombo: 40,
            updatedAt: 1,
          },
        },
        onClose: () => {},
        onSave: () => {},
        onExportSong: () => {},
        onResetScores: () => {},
        onDeleteSong: () => {},
      }),
    );
    expect(html).toContain("Edit Song");
    expect(html).toContain("Change Cover");
    expect(html).toContain("text-[16px]");
    expect(html).toContain("Song Title");
    expect(html).toContain("Artist or Subtitle");
    expect(html).toContain("Song Timing");
    expect(html).toContain("+25 ms");
    expect(html).toContain("Save Changes");
    expect(html).toContain("Export Chart (.zip)");
    expect(html).toContain("Reset Best Scores");
    expect(html).toContain("Delete Song");
    expect(html).not.toMatch(/#ff6b84/i);
    expect(html).not.toContain("aria-controls=");
    expect(html).not.toContain("aria-busy=");
    const deleteSongBtn = html.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Delete Song(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(deleteSongBtn, "Missing Delete Song button").not.toBeNull();
    expect(deleteSongBtn![0]).toContain("text-[#FF8FA3]");
    // Live timing readout must live outside the Song Timing <button>
    const timingBtn = html.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Song Timing(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(timingBtn, "Missing Song Timing button").not.toBeNull();
    expect(timingBtn![0]).not.toContain("aria-live=");
    expect(html).toMatch(
      /<span\b[^>]*class="sr-only"[^>]*role="status"[^>]*aria-live="polite"[^>]*aria-atomic="true"[^>]*>Song timing \+25 ms<\/span>/,
    );
    expect(html).not.toContain('id="sc-edit-title"');
    expect(html).not.toContain('id="sc-edit-artist"');
    expect(html).not.toContain('id="sc-song-edit-form"');
    expect(html).not.toContain("encoder delay");
    expect(html).not.toContain("chart file");

    // Busy saving & exporting states expose element-scoped disabled="", aria-busy="true", and disabled:cursor-not-allowed
    const busyEditHtml = renderToStaticMarkup(
      createElement(SongEditSheet, {
        song: SAMPLE_SONGS[1],
        personalBests: {
          "user-1::Medium": {
            bestAccuracy: 90,
            bestGrade: "A",
            bestMaxCombo: 40,
            updatedAt: 1,
          },
        },
        saving: true,
        exporting: true,
        onClose: () => {},
        onSave: () => {},
        onExportSong: () => {},
        onResetScores: () => {},
        onDeleteSong: () => {},
      }),
    );
    const busySaveBtn = busyEditHtml.match(
      /<button\b[^>]*type="submit"[^>]*>(?:(?!<\/button>)[\s\S])*?Saving…(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busySaveBtn, "Missing busy Save Changes button").not.toBeNull();
    expect(busySaveBtn![0]).toContain('disabled=""');
    expect(busySaveBtn![0]).toContain('aria-busy="true"');
    expect(busySaveBtn![0]).toContain("disabled:cursor-not-allowed");

    const busyExportBtn = busyEditHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Exporting…(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busyExportBtn, "Missing busy SongEditSheet Export button").not.toBeNull();
    expect(busyExportBtn![0]).toContain('disabled=""');
    expect(busyExportBtn![0]).toContain('aria-busy="true"');
    expect(busyExportBtn![0]).toContain("disabled:cursor-not-allowed");

    const busyCloseBtn = busyEditHtml.match(
      /<button\b[^>]*aria-label="Close"[^>]*>(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busyCloseBtn, "Missing busy Close button").not.toBeNull();
    expect(busyCloseBtn![0]).toContain('disabled=""');
    expect(busyCloseBtn![0]).toContain("disabled:cursor-not-allowed");

    const busyCoverBtn = busyEditHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Change Cover(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busyCoverBtn, "Missing busy Change Cover button").not.toBeNull();
    expect(busyCoverBtn![0]).toContain('disabled=""');
    expect(busyCoverBtn![0]).toContain("disabled:cursor-not-allowed");

    const busyResetBtn = busyEditHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Reset Best Scores(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busyResetBtn, "Missing busy Reset Best Scores button").not.toBeNull();
    expect(busyResetBtn![0]).toContain('disabled=""');
    expect(busyResetBtn![0]).toContain("disabled:cursor-not-allowed");

    const busyDeleteBtn = busyEditHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Delete Song(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busyDeleteBtn, "Missing busy Delete Song button").not.toBeNull();
    expect(busyDeleteBtn![0]).toContain('disabled=""');
    expect(busyDeleteBtn![0]).toContain("disabled:cursor-not-allowed");
  });

  it("renders SongEditSheet for starter track with zero fake/disabled inputs and clean attribution", () => {
    const html = renderToStaticMarkup(
      createElement(SongEditSheet, {
        song: SAMPLE_SONGS[0],
        personalBests: {},
        onClose: () => {},
        onExportSong: () => {},
        onResetScores: () => {},
      }),
    );
    expect(html).toContain("Song Info");
    expect(html).toContain("CC BY 4.0 Sample Attribution");
    expect(html).toContain("Export Chart (.zip)");
    expect(html).not.toContain("<input");
    expect(html).not.toContain("Change Cover");
    expect(html).not.toContain("Save Changes");
    expect(html).not.toContain("Delete Song");
    expect(html).not.toContain("Reset Best Scores");
  });

  it("renders PlayAlongScreen with Zen 1-Row HUD (Accuracy left, separated Difficulty/Lv N center, Pause right)", () => {
    const html = renderToStaticMarkup(
      createElement(PlayAlongScreen, {
        song: SAMPLE_SONGS[0],
        difficulty: "Hard",
        scrollSpeed: 1.0,
        scrollDirection: "down",
        autoplay: false,
        audioOffsetMs: 0,
        hapticsEnabled: true,
        onRecordResult: () => {},
        onStatusToast: () => {},
        onOpenSongSetup: () => {},
        onExit: () => {},
      }),
    );
    expect(html).toContain('aria-label="Pause game"');
    // Accuracy Top-Left, Pause Top-Right (strictly no "Ready" filler or fused "Hard Lv 8")
    expect(html.indexOf("--.-%")).toBeLessThan(html.indexOf('aria-label="Pause game"'));
    expect(html).toContain(">Hard<");
    expect(html).toContain("Lv 8");
    expect(html).toContain("text-[#FF6B84]");
    expect(html).not.toContain("Hard Lv 8");
    expect(html).not.toContain(">Ready<");
    expect(html).toContain("Cyberpunk Moonlight");
    expect(html).toContain("Get ready");
    expect(html).toContain("sc-countdown-pop");
    expect(html).toContain(">3<");
    expect(html).toMatch(/text-\[#94A3B8\][^>]*>--\.-%/);
    expect(html).not.toContain("100.0%");
    expect(html).toContain("sc-safe-top-bar");
    expect(html).toContain('role="progressbar"');
    expect(html).toContain('aria-valuetext="0%"');
    expect(html).toContain("scaleX(0)");
    expect(html).toMatch(/<div\b[^>]*role="region"[^>]*aria-label="Playfield touch lanes"[^>]*>/);
    expect(html).toMatch(/<div\b[^>]*aria-live="assertive"[^>]*aria-atomic="true"[^>]*>/);
    expect(html).toContain("absolute inset-0");
    expect(html).not.toContain("GET READY");
    expect(html).not.toContain("fixed inset-0");
    expect(html).not.toContain("<select");
    expect(html).not.toContain("Start Play Along");
    expect(html).not.toContain("Mute");

    const easyHtml = renderToStaticMarkup(
      createElement(PlayAlongScreen, {
        song: SAMPLE_SONGS[0],
        difficulty: "Easy",
        scrollSpeed: 1.0,
        scrollDirection: "down",
        autoplay: false,
        audioOffsetMs: 0,
        hapticsEnabled: true,
        onRecordResult: () => {},
        onStatusToast: () => {},
        onOpenSongSetup: () => {},
        onExit: () => {},
      }),
    );
    expect(easyHtml).toContain(">Easy<");
    expect(easyHtml).toContain("Lv 3");
    expect(easyHtml).toContain("text-[#34D399]");
    expect(easyHtml).not.toContain("text-[#FF6B84]");

    const autoHtml = renderToStaticMarkup(
      createElement(PlayAlongScreen, {
        song: SAMPLE_SONGS[0],
        difficulty: "Hard",
        scrollSpeed: 1.0,
        scrollDirection: "down",
        autoplay: true,
        audioOffsetMs: 0,
        hapticsEnabled: true,
        onRecordResult: () => {},
        onStatusToast: () => {},
        onOpenSongSetup: () => {},
        onExit: () => {},
      }),
    );
    expect(autoHtml).toContain(">Autoplay<");
    // Autoplay HUD must NEVER overwrite the real difficulty name with "Watch" or "Autoplay"
    expect(autoHtml).toContain(">Hard<");
    expect(autoHtml).toContain("Lv 8");
    expect(autoHtml).not.toContain(">Watch<");
    expect(autoHtml).not.toContain("--.-%");
  });

  it("clamps PlayAlongHud accuracy/progress edge cases, renders GPU scaleX progressbar, and builds autoplay summaries", () => {
    const midHtml = renderToStaticMarkup(
      createElement(PlayAlongHud, {
        songTitle: "Neon Pulse",
        activeDifficulty: "Hard",
        activeMeter: 8,
        autoplay: false,
        hudAccuracy: 94.2,
        progressPct: 45.6,
        onPause: () => {},
      }),
    );
    expect(midHtml).toContain(
      '<span class="sr-only">Accuracy 94.2%</span><span aria-hidden="true" class="text-[15px] font-bold leading-none text-[#F8FAFC]">94.2%</span>',
    );
    expect(midHtml).toContain('aria-valuemin="0"');
    expect(midHtml).toContain('aria-valuemax="100"');
    expect(midHtml).toContain('aria-valuenow="46"');
    expect(midHtml).toContain('aria-valuetext="46%"');
    expect(midHtml).toContain("scaleX(0.456)");
    expect(midHtml).not.toContain("transition-[width]");

    for (const [acc, pct, expectedAcc, expectedCls, expectedPct, expectedScale] of [
      [Number.NaN, Number.NaN, "Accuracy pending", "text-[#94A3B8]", 0, "scaleX(0)"],
      [Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY, "Accuracy pending", "text-[#94A3B8]", 0, "scaleX(0)"],
      [Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY, "Accuracy pending", "text-[#94A3B8]", 0, "scaleX(0)"],
      [-5, -20, "Accuracy 0.0%", "text-[#F8FAFC]", 0, "scaleX(0)"],
      [120, 250, "Accuracy 100.0%", "text-[#F8FAFC]", 100, "scaleX(1)"],
    ] as const) {
      const edgeHtml = renderToStaticMarkup(
        createElement(PlayAlongHud, {
          songTitle: "Edge Track",
          activeDifficulty: "Easy",
          activeMeter: 3,
          autoplay: false,
          hudAccuracy: acc,
          progressPct: pct,
          onPause: () => {},
        }),
      );
      expect(edgeHtml).not.toContain("NaN");
      expect(edgeHtml).not.toContain("Infinity");
      expect(edgeHtml).toContain(`<span class="sr-only">${expectedAcc}</span>`);
      expect(edgeHtml).toContain(expectedCls);
      expect(edgeHtml).toContain(`aria-valuenow="${expectedPct}"`);
      expect(edgeHtml).toContain(`aria-valuetext="${expectedPct}%"`);
      expect(edgeHtml).toContain(expectedScale);
    }

    const resumeOverlayHtml = renderToStaticMarkup(
      createElement(PlayAlongCountdownOverlay, {
        mode: "countdown",
        countdownNum: 2,
      }),
    );
    expect(resumeOverlayHtml).toMatch(/aria-live="assertive"[^>]*aria-atomic="true"/);
    expect(resumeOverlayHtml).toContain("Resuming");
    expect(resumeOverlayHtml).toContain(">2<");

    const summary = buildAutoplaySummary([
      { beat: 0, timeSec: 0, col: 0, kind: "tap", quant: 4 },
      { beat: 1, timeSec: 0.5, col: 1, kind: "hold", quant: 4, endBeat: 2, endTimeSec: 1.0 },
      { beat: 2, timeSec: 1.0, col: 2, kind: "roll", quant: 4, endBeat: 3, endTimeSec: 1.5 },
      { beat: 3, timeSec: 1.5, col: 3, kind: "mine", quant: 4 },
    ]);
    expect(summary.totalNotes).toBe(3);
    expect(summary.counts.marvelous).toBe(3);
    expect(summary.holdOkCount).toBe(2);
    expect(summary.holdNgCount).toBe(0);
    expect(summary.accuracyPct).toBe(100);
    expect(summary.grade).toBe("S");
    expect(summary.fullCombo).toBe(true);
  });

  it("computes crisp 3-2-1 countdown steps for start and resume countdowns", () => {
    expect(START_COUNTDOWN_SEC).toBe(1.8);
    expect(RESUME_COUNTDOWN_SEC).toBe(1.8);
    expect(computeCountdownStep(1.8, 1.8)).toBe(3);
    expect(computeCountdownStep(1.21, 1.8)).toBe(3);
    expect(computeCountdownStep(1.2, 1.8)).toBe(2);
    expect(computeCountdownStep(0.61, 1.8)).toBe(2);
    expect(computeCountdownStep(0.6, 1.8)).toBe(1);
    expect(computeCountdownStep(0.01, 1.8)).toBe(1);
    expect(computeCountdownStep(0, 1.8)).toBe(1);
    expect(computeCountdownStep(-0.5, 1.8)).toBe(1);
    expect(computeCountdownStep(Number.NaN, 1.8)).toBe(1);
    expect(computeCountdownStep(5.0, 1.8)).toBe(3);
  });

  it("renders starter jacketUrl at 1:1 scale-100 without -bg.png zoom crop", () => {
    const starterWithJacket: LibrarySong = {
      ...SAMPLE_SONGS[0],
      jacketUrl: "./samples/cyberpunk-moonlight-jacket.png",
    };
    const html = renderToStaticMarkup(
      createElement(LibraryScreen, {
        songs: [starterWithJacket],
        personalBests: {},
        loading: false,
        onPlaySong: () => {},
        onEditSong: () => {},
        onGoToGenerate: () => {},
      }),
    );
    expect(html).toContain('src="./samples/cyberpunk-moonlight-jacket.png"');
    expect(html).toContain("scale-100");
    expect(html).not.toContain("scale-[1.28]");
    expect(html).not.toContain('src="./samples/cyberpunk-moonlight-bg.png"');
  });

  it("renders frameless PlayResultsView with monotonic ramp, plain-English Timing details, silent DifficultyStepper, and NO calibration mutator", () => {
    const html = renderToStaticMarkup(
      createElement(PlayResultsView, {
        songTitle: "Cyberpunk Moonlight",
        difficulty: "Hard",
        meter: 8,
        summary: {
          counts: { marvelous: 40, perfect: 10, great: 2, good: 0, miss: 0 },
          okCount: 4,
          ngCount: 0,
          holdOkCount: 4,
          holdNgCount: 0,
          earlyCount: 2,
          lateCount: 10,
          meanOffsetMs: 32,
          fullCombo: true,
          combo: 52,
          maxCombo: 52,
          judgedCount: 56,
          totalNotes: 52,
          accuracyPct: 97.9,
          grade: "S",
        },
        audioOffsetMs: 10,
        autoplay: false,
        isNewBest: true,
        availableDifficulties: [
          { difficulty: "Easy", meter: 3 },
          { difficulty: "Medium", meter: 6 },
          { difficulty: "Hard", meter: 8 },
          { difficulty: "Challenge", meter: 10 },
        ],
        onPlayAgain: () => {},
        onSelectDifficulty: () => {},
        onOpenSongSetup: () => {},
        onExportSm: () => {},
        onExitLibrary: () => {},
      }),
    );
    expect(html).toContain("97.9%");
    expect(html).toContain("Full Combo");
    expect(html).toContain("New Best");
    expect(html).toContain("Marvelous");
    expect(html).toContain("4 OK");
    expect(html).toContain("Timing details");
    expect(html).toContain("32 ms late");
    expect(html).not.toContain("+32 ms");
    // Monotonic ramp: Cyan -> Emerald -> Amber -> Slate -> Crimson
    expect(html).toContain("#38BDF8");
    expect(html).toContain("#10B981");
    expect(html).toContain("#F59E0B");
    expect(html).toContain("#64748B");
    expect(html).toContain("#FF3B5C");
    // Regression guard: ending screen must never expose a one-tap global calibration mutator
    expect(html).not.toMatch(/calibrat|apply/i);
    expect(html).toContain("Play again");
    expect(html).toContain("Easier difficulty");
    expect(html).toContain("Harder difficulty");
    expect(html).not.toContain("Try a new difficulty");
    expect(html).not.toContain("Suggested:");
    expect(html).not.toContain("Song Setup");
    expect(html).toContain("Export");
    expect(html).not.toContain("aria-busy=");
    expect(html).not.toContain("aria-controls=");
    expect(html).toContain(">Back<");
    expect(html).toContain("Back to library");
    expect(html).toContain("bg-[#0B0F18] border border-white/[0.1]");
    expect(html).not.toContain(">Library<");
    expect(html).toContain("my-auto");
    expect(html).toContain("bg-[#06080C] flex flex-col");
    expect(html).not.toContain("bg-[#06080C]/95");
    expect(html).not.toContain("<footer");

    // Expanded Timing details wires aria-controls to the live panel id, and exporting exposes aria-busy="true"
    const expandedBusyResultsHtml = renderToStaticMarkup(
      createElement(PlayResultsView, {
        songTitle: "Cyberpunk Moonlight",
        difficulty: "Hard",
        meter: 8,
        summary: {
          counts: { marvelous: 20, perfect: 5, great: 0, good: 0, miss: 0 },
          okCount: 0,
          ngCount: 0,
          holdOkCount: 0,
          holdNgCount: 0,
          earlyCount: 2,
          lateCount: 3,
          meanOffsetMs: 5,
          fullCombo: true,
          combo: 25,
          maxCombo: 25,
          judgedCount: 25,
          totalNotes: 25,
          accuracyPct: 99,
          grade: "S",
        },
        audioOffsetMs: 0,
        autoplay: false,
        isNewBest: false,
        exporting: true,
        initialTimingOpen: true,
        onPlayAgain: () => {},
        onExportSm: () => {},
        onExitLibrary: () => {},
      }),
    );
    const timingToggleBtn = expandedBusyResultsHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Timing details(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(timingToggleBtn, "Missing expanded Timing details button").not.toBeNull();
    const timingOpenTag = timingToggleBtn![0].match(/^<button\b[^>]*>/)![0];
    expect(timingOpenTag).toContain('aria-expanded="true"');
    const controlsMatch = timingOpenTag.match(/aria-controls="([^"]+)"/);
    expect(controlsMatch, "Expanded Timing details button missing aria-controls").not.toBeNull();
    const panelIdMatches = expandedBusyResultsHtml.match(
      new RegExp(`id="${controlsMatch![1].replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"`, "g"),
    );
    expect(panelIdMatches, "Timing panel id must appear exactly once").toHaveLength(1);

    const busyResultsExportBtn = expandedBusyResultsHtml.match(
      /<button\b[^>]*aria-label="Exporting Cyberpunk Moonlight"[^>]*>(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busyResultsExportBtn, "Missing busy PlayResultsView Export button").not.toBeNull();
    expect(busyResultsExportBtn![0]).toContain('disabled=""');
    expect(busyResultsExportBtn![0]).toContain('aria-busy="true"');
    expect(busyResultsExportBtn![0]).toContain("disabled:cursor-not-allowed");
    expect(busyResultsExportBtn![0]).toContain("Exporting…");

    // Autoplay finish renders honest Autoplay complete view (ZERO fake S / 100% / Full Combo win screen)
    const autoplayDoneHtml = renderToStaticMarkup(
      createElement(PlayResultsView, {
        songTitle: "Cyberpunk Moonlight",
        difficulty: "Hard",
        meter: 8,
        summary: {
          counts: { marvelous: 52, perfect: 0, great: 0, good: 0, miss: 0 },
          okCount: 0,
          ngCount: 0,
          holdOkCount: 0,
          holdNgCount: 0,
          earlyCount: 0,
          lateCount: 0,
          meanOffsetMs: null,
          fullCombo: true,
          combo: 52,
          maxCombo: 52,
          judgedCount: 52,
          totalNotes: 52,
          accuracyPct: 100,
          grade: "S",
        },
        audioOffsetMs: 0,
        autoplay: true,
        isNewBest: false,
        availableDifficulties: [
          { difficulty: "Easy", meter: 3 },
          { difficulty: "Hard", meter: 8 },
        ],
        onPlayAgain: () => {},
        onPlayManually: () => {},
        onSelectDifficulty: () => {},
        onExportSm: () => {},
        onExitLibrary: () => {},
      }),
    );
    expect(autoplayDoneHtml).toContain("Autoplay complete");
    expect(autoplayDoneHtml).toContain(">Hard<");
    expect(autoplayDoneHtml).toContain("Lv 8");
    expect(autoplayDoneHtml).toContain(">Play<");
    expect(autoplayDoneHtml).toContain("Replay Autoplay");
    expect(autoplayDoneHtml).toContain("Back to library");
    expect(autoplayDoneHtml).not.toContain(">Watch<");
    expect(autoplayDoneHtml).not.toContain("100.0%");
    expect(autoplayDoneHtml).not.toContain("Full Combo");
    expect(autoplayDoneHtml).not.toContain("Marvelous");
    expect(autoplayDoneHtml).not.toContain(">S<");
  });

  it("keeps PlayResultsView free of calibration buttons on large negative meanOffsetMs and shows plain-English early summary", () => {
    const html = renderToStaticMarkup(
      createElement(PlayResultsView, {
        songTitle: "Cyberpunk Moonlight",
        difficulty: "Hard",
        meter: 8,
        summary: {
          counts: { marvelous: 20, perfect: 5, great: 0, good: 0, miss: 0 },
          okCount: 0,
          ngCount: 0,
          holdOkCount: 0,
          holdNgCount: 0,
          earlyCount: 12,
          lateCount: 1,
          meanOffsetMs: -48,
          fullCombo: true,
          combo: 25,
          maxCombo: 25,
          judgedCount: 25,
          totalNotes: 25,
          accuracyPct: 99.0,
          grade: "S",
        },
        audioOffsetMs: 0,
        autoplay: false,
        isNewBest: false,
        onPlayAgain: () => {},
        onExportSm: () => {},
        onExitLibrary: () => {},
      }),
    );
    expect(html).toContain(">Hard<");
    expect(html).toContain("Lv 8");
    expect(html).toContain("text-[#FF6B84]");
    expect(html).toContain("48 ms early");
    expect(html).not.toContain("-48 ms");
    expect(html).toContain("/ 25");
    expect(html).not.toMatch(/calibrat|apply/i);
    // Omitted onSelectDifficulty hides DifficultyStepper cleanly
    expect(html).not.toContain("Easier difficulty");

    // Ghost-tap misses never inflate Notes Hit denominator beyond totalNotes,
    // and expanded Timing details render all 3 buckets + 3-segment bar summing to hitsTotal
    const ghostMobileHtml = renderToStaticMarkup(
      createElement(PlayResultsView, {
        songTitle: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        summary: {
          counts: { marvelous: 165, perfect: 85, great: 38, good: 5, miss: 7 },
          okCount: 0,
          ngCount: 0,
          holdOkCount: 0,
          holdNgCount: 0,
          earlyCount: 15,
          lateCount: 113,
          meanOffsetMs: 20,
          fullCombo: false,
          combo: 12,
          maxCombo: 135,
          judgedCount: 300,
          totalNotes: 297,
          accuracyPct: 90.6,
          grade: "A",
        },
        audioOffsetMs: 0,
        autoplay: false,
        isNewBest: false,
        initialTimingOpen: true,
        onPlayAgain: () => {},
        onExportSm: () => {},
        onExitLibrary: () => {},
      }),
    );
    expect(ghostMobileHtml).toMatch(/293<span[^>]*>\s*\/ 297<\/span>/);
    expect(ghostMobileHtml).not.toContain("293/300");
    expect(ghostMobileHtml).not.toContain("/ 300");
    expect(ghostMobileHtml).toContain('title="4 missed notes · 3 extra taps"');
    expect(ghostMobileHtml).toContain('<span class="sr-only"> (4 missed notes · 3 extra taps)</span>');
    expect(ghostMobileHtml).not.toMatch(/<div[^>]*aria-label="Miss:/);
    expect(ghostMobileHtml).toContain("Early 15");
    expect(ghostMobileHtml).toContain("On beat 165");
    expect(ghostMobileHtml).toContain("Late 113");
    expect(ghostMobileHtml).toContain("bg-[#38BDF8]");
    expect(ghostMobileHtml).toContain("bg-[#10B981]");
    expect(ghostMobileHtml).toContain("bg-[#F59E0B]");

    // All-Marvelous Mobile App run keeps 100% emerald On beat bar; zero-hit hides timing breakdown
    const allMarvelousMobileHtml = renderToStaticMarkup(
      createElement(PlayResultsView, {
        songTitle: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        summary: {
          counts: { marvelous: 297, perfect: 0, great: 0, good: 0, miss: 0 },
          okCount: 0,
          ngCount: 0,
          holdOkCount: 0,
          holdNgCount: 0,
          earlyCount: 0,
          lateCount: 0,
          meanOffsetMs: 0,
          fullCombo: true,
          combo: 297,
          maxCombo: 297,
          judgedCount: 297,
          totalNotes: 297,
          accuracyPct: 100,
          grade: "S",
        },
        audioOffsetMs: 0,
        autoplay: false,
        isNewBest: true,
        initialTimingOpen: true,
        onPlayAgain: () => {},
        onExportSm: () => {},
        onExitLibrary: () => {},
      }),
    );
    expect(allMarvelousMobileHtml).toContain("On beat 297");
    expect(allMarvelousMobileHtml).toContain('bg-[#10B981]" style="width:100%"');

    const zeroHitMobileHtml = renderToStaticMarkup(
      createElement(PlayResultsView, {
        songTitle: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        summary: {
          counts: { marvelous: 0, perfect: 0, great: 0, good: 0, miss: 50 },
          okCount: 0,
          ngCount: 0,
          holdOkCount: 0,
          holdNgCount: 0,
          earlyCount: 0,
          lateCount: 0,
          meanOffsetMs: null,
          fullCombo: false,
          combo: 0,
          maxCombo: 0,
          judgedCount: 50,
          totalNotes: 50,
          accuracyPct: 0,
          grade: "D",
        },
        audioOffsetMs: 0,
        autoplay: false,
        isNewBest: false,
        initialTimingOpen: true,
        onPlayAgain: () => {},
        onExportSm: () => {},
        onExitLibrary: () => {},
      }),
    );
    expect(zeroHitMobileHtml).not.toContain("Early 0");
    expect(zeroHitMobileHtml).not.toContain("On beat 0");
  });

  it("hides DifficultyStepper on single-chart songs and clamps non-finite accuracy on PlayResultsView", () => {
    const baseSummary = {
      counts: { marvelous: 5, perfect: 5, great: 5, good: 5, miss: 30 },
      okCount: 0,
      ngCount: 0,
      holdOkCount: 0,
      holdNgCount: 0,
      earlyCount: 10,
      lateCount: 10,
      meanOffsetMs: 0,
      fullCombo: false,
      combo: 4,
      maxCombo: 4,
      judgedCount: 50,
      totalNotes: 50,
      accuracyPct: 49.0,
      grade: "D" as const,
    };

    const multiChartHtml = renderToStaticMarkup(
      createElement(PlayResultsView, {
        songTitle: "Fight for Better Future",
        difficulty: "Hard",
        meter: 8,
        summary: baseSummary,
        audioOffsetMs: 0,
        autoplay: false,
        isNewBest: false,
        availableDifficulties: [
          { difficulty: "Easy", meter: 3 },
          { difficulty: "Medium", meter: 6 },
          { difficulty: "Hard", meter: 8 },
          { difficulty: "Challenge", meter: 10 },
        ],
        onPlayAgain: () => {},
        onSelectDifficulty: () => {},
        onExportSm: () => {},
        onExitLibrary: () => {},
      }),
    );
    expect(multiChartHtml).toContain("Easier difficulty");
    expect(multiChartHtml).toContain("On beat");
    expect(multiChartHtml).not.toContain("Try a new difficulty");

    const singleChartHtml = renderToStaticMarkup(
      createElement(PlayResultsView, {
        songTitle: "Solo Track",
        difficulty: "Hard",
        meter: 8,
        summary: { ...baseSummary, accuracyPct: Number.NaN },
        audioOffsetMs: 0,
        autoplay: false,
        isNewBest: false,
        availableDifficulties: [{ difficulty: "Hard", meter: 8 }],
        onPlayAgain: () => {},
        onSelectDifficulty: () => {},
        onExportSm: () => {},
        onExitLibrary: () => {},
      }),
    );
    expect(singleChartHtml).not.toContain("Easier difficulty");
    expect(singleChartHtml).toContain("0.0%");
    expect(singleChartHtml).not.toContain("NaN%");
  });

  it("preserves newer sibling audio unlock sequence during same-song difficulty switch while releasing on normal exit", () => {
    // Same-song difficulty switch bumped scUnlockSeq from "1" to "2" on shared audio -> preserve it
    expect(shouldReleaseAudioOnUnmount(false, "2", "1")).toBe(false);
    // Normal exit (sequence unchanged) -> release audio
    expect(shouldReleaseAudioOnUnmount(false, "1", "1")).toBe(true);
    // Shared audio with no sequence -> release audio
    expect(shouldReleaseAudioOnUnmount(false, undefined, undefined)).toBe(true);
    // Privately owned audio element -> always release
    expect(shouldReleaseAudioOnUnmount(true, "2", "1")).toBe(true);
  });

  it("renders GenerateScreen pre-generate studio with audio preview, title/artist inputs, and cover picker", () => {
    const html = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "idle",
        selectedAudio: {
          filename: "my-song.mp3",
          title: "my song",
          mimeType: "audio/mpeg",
          ext: "mp3",
          sizeBytes: 2_500_000,
          durationSec: 95,
          blob: new Blob(["abc"], { type: "audio/mpeg" }),
        },
        customTitle: "My Song",
        customArtist: "Studio Artist",
        customCover: null,
        elapsedSec: 0,
        statusHint: "Ready",
        errorMsg: null,
        pendingJob: null,
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(html).toContain("Audio preview");
    expect(html).toContain("Play audio preview");
    expect(html).toContain("Preview audio position");
    expect(html).toContain("Rewind preview (−10s)");
    expect(html).toContain("Skip preview forward (+10s)");
    expect(html).toContain("−10s");
    expect(html).toContain("+10s");
    expect(html).toContain("sc-preview-range");
    expect(html).toContain("my-song.mp3");
    expect(html).toContain("Song Title");
    expect(html).toContain("Artist (optional)");
    expect(html).toContain("Cover art");
    expect(html).toContain("Default");
    expect(html).not.toContain('id="sc-gen-title"');
    expect(html).not.toContain('id="sc-gen-artist"');
    expect(html).toContain('role="region" aria-label="Audio preview"');
    expect(html).toContain('aria-label="Cover art, default: choose custom cover image"');
    expect(html).toContain('aria-label="Choose cover image"');
    expect(html).toContain('aria-label="Change audio file"');

    // Direct AudioPreviewCard SSR check for atomic previewError status
    const previewErrHtml = renderToStaticMarkup(
      createElement(AudioPreviewCard, {
        filename: "clip.ogg",
        sizeBytes: 512_000,
        previewState: "idle",
        previewTime: 0,
        previewDuration: 0,
        fallbackDurationSec: 0,
        previewError: "Preview could not play this format.",
        onTogglePreview: () => {},
        onSeekPreview: () => {},
        onStepPreview: () => {},
      }),
    );
    expect(previewErrHtml).toMatch(
      /<p\b(?=[^>]*\brole="status")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*>Preview could not play this format\.<\/p>/,
    );

    // Custom cover set exposes disambiguating "Change cover image" label alongside "Change audio file"
    const customCoverHtml = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "idle",
        selectedAudio: {
          filename: "my-song.mp3",
          title: "my song",
          mimeType: "audio/mpeg",
          ext: "mp3",
          sizeBytes: 2_500_000,
          durationSec: 95,
          blob: new Blob(["abc"], { type: "audio/mpeg" }),
        },
        customTitle: "My Song",
        customArtist: "",
        customCover: {
          filename: "cover.png",
          mimeType: "image/png",
          bytes: new Uint8Array([1, 2, 3]),
          previewUrl: "blob:cover",
        },
        elapsedSec: 0,
        statusHint: "Ready",
        errorMsg: null,
        pendingJob: null,
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(customCoverHtml).toContain(
      'aria-label="cover.png, custom cover: change image"',
    );
    expect(customCoverHtml).toContain('aria-label="Change cover image"');
    expect(customCoverHtml).toContain('aria-label="Change audio file"');
    expect(customCoverHtml).toContain('aria-label="Remove custom cover"');
    expect(html).not.toContain("—");
    expect(html).not.toContain("pt-safe-top");
    expect(html).toContain("Generate Chart");

    // Preview seek helpers clamp cleanly & error/session helpers behave deterministically
    expect(clampPreviewTime(-5, 95)).toBe(0);
    expect(clampPreviewTime(120, 95)).toBe(95);
    expect(clampPreviewTime(Number.NaN, 95)).toBe(0);
    expect(stepPreviewTime(4, -10, 95)).toBe(0);
    expect(stepPreviewTime(12, 10, 95)).toBe(22);
    expect(stepPreviewTime(90, 10, 95)).toBe(95);

    expect(resolvePreviewAudioErrorMessage({ name: "AbortError" })).toBeNull();
    expect(resolvePreviewAudioErrorMessage({ name: "NotSupportedError" })).toContain(
      "still generate a chart",
    );
    expect(resolvePreviewAudioErrorMessage(new Error("decode failed"))).toContain(
      "Tap Play to try again",
    );

    // Unknown duration (durationSec=0) announces unknown duration instead of "0:01"
    const unknownDurHtml = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "idle",
        selectedAudio: {
          filename: "stream.ogg",
          title: "stream",
          mimeType: "audio/ogg",
          ext: "ogg",
          sizeBytes: 1_200_000,
          durationSec: 0,
          blob: new Blob(["abc"], { type: "audio/ogg" }),
        },
        customTitle: "Stream",
        customArtist: "",
        customCover: null,
        elapsedSec: 0,
        statusHint: "Ready",
        errorMsg: null,
        pendingJob: null,
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(unknownDurHtml).toContain("of unknown duration");
    expect(unknownDurHtml).not.toContain("of 0:01");
    expect(unknownDurHtml).toContain("disabled:cursor-not-allowed");
    expect(unknownDurHtml).toMatch(/aria-label="Preview audio position"[^>]*disabled=""|disabled=""[^>]*aria-label="Preview audio position"/);
    expect(unknownDurHtml).toMatch(/aria-label="Rewind preview \(−10s\)"[^>]*disabled=""|disabled=""[^>]*aria-label="Rewind preview \(−10s\)"/);
    expect(unknownDurHtml).toMatch(/aria-label="Skip preview forward \(\+10s\)"[^>]*disabled=""|disabled=""[^>]*aria-label="Skip preview forward \(\+10s\)"/);
    const titleLabelFor = unknownDurHtml.match(/<label\b[^>]*for="([^"]+)"[^>]*>Song Title<\/label>/)?.[1] ?? "";
    expect(titleLabelFor, "Missing Song Title label for attribute").toBeTruthy();
    const titleInputTag =
      unknownDurHtml.match(
        new RegExp(`<input\\b[^>]*id="${titleLabelFor.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"[^>]*>`),
      )?.[0] ?? "";
    expect(titleInputTag).toMatch(/\brequired(?:="")?(?=[\s>])/);
    expect(titleInputTag).toContain('aria-required="true"');
    const artistLabelFor =
      unknownDurHtml.match(/<label\b[^>]*for="([^"]+)"[^>]*>Artist \(optional\)<\/label>/)?.[1] ?? "";
    expect(artistLabelFor, "Missing Artist label for attribute").toBeTruthy();
    expect(artistLabelFor).not.toBe(titleLabelFor);
    expect(unknownDurHtml).toMatch(
      new RegExp(`<input\\b[^>]*id="${artistLabelFor.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"[^>]*>`),
    );

    // Non-finite and negative durationSec values never leak NaN/Infinity into range or progress bar
    for (const badDur of [Number.NaN, -5, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      const badDurHtml = renderToStaticMarkup(
        createElement(GenerateScreen, {
          phase: "idle",
          selectedAudio: {
            filename: "broken.mp3",
            title: "Broken",
            ext: "mp3",
            mimeType: "audio/mpeg",
            sizeBytes: 1234,
            durationSec: badDur,
            blob: new Blob([new Uint8Array(4)], { type: "audio/mpeg" }),
          },
          customTitle: "Broken",
          customArtist: "",
          customCover: null,
          elapsedSec: 0,
          statusHint: "Ready",
          errorMsg: null,
          pendingJob: null,
          onChangeTitle: () => {},
          onChangeArtist: () => {},
          onChangeCover: () => {},
          onPickAudio: () => {},
          onStartGenerate: () => {},
          onClearSelected: () => {},
          onResumePending: () => {},
          onDiscardPending: () => {},
        }),
      );
      expect(badDurHtml).not.toContain("NaN");
      expect(badDurHtml).not.toContain("Infinity");
      expect(badDurHtml).toContain("of unknown duration");
      const badRange = badDurHtml.match(/<input\b[^>]*type="range"[^>]*>/)?.[0] ?? "";
      expect(badRange).toContain('max="1"');
      expect(badRange).toContain('value="0"');
      expect(badDurHtml).toContain("width:0%");
    }
  });

  it("renders GenerateScreen honest 3-step live pipeline with indeterminate bar and player-first copy", () => {
    const uploadingHtml = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "uploading",
        selectedAudio: null,
        customTitle: "Midnight Run",
        customArtist: "",
        customCover: null,
        elapsedSec: 3,
        statusHint: "Uploading your song…",
        errorMsg: null,
        pendingJob: null,
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    const upProgressTag = uploadingHtml.match(/<div\b[^>]*role="progressbar"[^>]*>/)?.[0] ?? "";
    expect(upProgressTag).toContain('aria-valuetext="Uploading audio"');
    expect(uploadingHtml).toMatch(/<li\b[^>]*aria-current="step"[^>]*>[\s\S]*?Uploading audio<\/span><\/li>/);
    const upStatusSpan = uploadingHtml.match(/<span\b[^>]*role="status"[^>]*>[\s\S]*?<\/span>/)?.[0] ?? "";
    expect(upStatusSpan).toContain('aria-live="polite"');
    expect(upStatusSpan).toContain('aria-atomic="true"');
    expect(upStatusSpan).toContain("Uploading your song…");
    expect(upStatusSpan).not.toContain("Safe to switch apps");

    // Even at 56s elapsed while chart creation is still running, never falsely complete step 2 or show backend jargon.
    const html = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "generating",
        selectedAudio: null,
        customTitle: "Midnight Run",
        customArtist: "",
        customCover: null,
        elapsedSec: 56,
        statusHint: "Working on charts.",
        errorMsg: null,
        pendingJob: null,
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(html).toContain("Uploading audio");
    expect(html).toContain("Creating charts");
    expect(html).toContain("Saving to Library");
    expect(html).toContain("sc-progress-indeterminate");
    expect(html).not.toContain("aria-valuenow");
    expect(html).toContain("Taking a moment to start up");
    expect(html).not.toMatch(/cloud GPU|cold start/i);
    expect(html.match(/role="progressbar"/g)?.length).toBe(1);
    const genProgressTag = html.match(/<div\b[^>]*role="progressbar"[^>]*>/)?.[0] ?? "";
    expect(genProgressTag).toContain('aria-valuetext="Creating charts"');
    expect(html).toContain('aria-busy="true"');
    expect(html).toMatch(/<li\b[^>]*>[\s\S]*?<span\b[^>]*aria-hidden="true"[^>]*>[\s\S]*?<\/span><span>Uploading audio<\/span><span class="sr-only"> \(completed\)<\/span><\/li>/);
    expect(html).toMatch(/<li\b[^>]*aria-current="step"[^>]*>[\s\S]*?<span\b[^>]*aria-hidden="true"[^>]*>2<\/span><span>Creating charts<\/span><\/li>/);
    const genStatusSpan = html.match(/<span\b[^>]*role="status"[^>]*>[\s\S]*?<\/span>/)?.[0] ?? "";
    expect(genStatusSpan).toContain('aria-live="polite"');
    expect(genStatusSpan).toContain('aria-atomic="true"');
    expect(genStatusSpan).not.toContain("aria-busy=");
    expect(genStatusSpan).not.toContain("0:56");
    expect(genStatusSpan).not.toContain("Safe to switch apps");

    // Only once real saving begins should the bar fill deterministically to 100%
    const savingHtml = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "saving",
        selectedAudio: null,
        customTitle: "Midnight Run",
        customArtist: "",
        customCover: null,
        elapsedSec: 58,
        statusHint: "Saving to your library…",
        errorMsg: null,
        pendingJob: null,
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(savingHtml).not.toContain("sc-progress-indeterminate");
    expect(savingHtml).toContain('aria-valuenow="100"');
    expect(savingHtml).toContain('aria-valuetext="100%, Saving to Library"');
    expect(savingHtml).toMatch(/<li\b[^>]*aria-current="step"[^>]*>[\s\S]*?Saving to Library<\/span><\/li>/);
    const savingStatusSpan = savingHtml.match(/<span\b[^>]*role="status"[^>]*>[\s\S]*?<\/span>/)?.[0] ?? "";
    expect(savingStatusSpan).toContain('aria-live="polite"');
    expect(savingStatusSpan).toContain('aria-atomic="true"');
    expect(savingStatusSpan).toContain("Saving to your library…");
    expect(savingStatusSpan).not.toContain("aria-busy=");
  });

  it("renders GenerateScreen with pending-job resume banner and minimal privacy line", () => {
    const html = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "idle",
        selectedAudio: null,
        customTitle: "",
        customArtist: "",
        customCover: null,
        elapsedSec: 0,
        statusHint: "Ready",
        errorMsg: null,
        pendingJob: {
          jobId: "job-1",
          localAudioPath: "pending/job-1.mp3",
          audioFilename: "track.mp3",
          audioMimeType: "audio/mpeg",
          audioSizeBytes: 1234,
          title: "Pending Track",
          createdAt: 1,
        },
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(html).toContain("Chart ready to resume");
    expect(html).toContain("Pending Track");
    const pendingSectionTag =
      html.match(/<section\b[^>]*aria-label="Pending chart"[^>]*>/)?.[0] ?? "";
    expect(pendingSectionTag, "Pending chart section missing aria-label").toBeTruthy();
    expect(pendingSectionTag).not.toContain('role="status"');
    const pendingStatusDiv =
      html.match(/<div\b[^>]*role="status"[^>]*>[\s\S]*?<\/div>/)?.[0] ?? "";
    expect(pendingStatusDiv).toContain('aria-live="polite"');
    expect(pendingStatusDiv).toContain('aria-atomic="true"');
    expect(pendingStatusDiv).toContain("Chart ready to resume");
    expect(pendingStatusDiv).not.toContain("<button");
    expect(html).toContain("Select Audio File");
    expect(html).toContain("We never save your audio.");
    expect(html).not.toMatch(/(?:Your )?audio is (?:removed|not kept|deleted|never stored online)/i);
    expect(html).not.toMatch(/ephemerally|storage permission|system picker|our servers/i);

    // Pure idle Add Song screen stays calm and task-focused: zero marketing pitch strips, fake 01-03 <ol>, or idle cyan chrome
    const idleHtml = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "idle",
        selectedAudio: null,
        customTitle: "",
        customArtist: "",
        customCover: null,
        elapsedSec: 0,
        statusHint: "Ready",
        errorMsg: null,
        pendingJob: null,
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(idleHtml).toContain("Select Audio File");
    expect(idleHtml).toContain("We never save your audio.");
    expect(idleHtml).not.toMatch(/(?:Your )?audio is (?:removed|not kept|deleted|never stored online)/i);
    expect(idleHtml).not.toContain("<ol");
    expect(idleHtml).not.toContain("<dl");
    expect(idleHtml).not.toMatch(/\b(?:Any song|Beat-synced|5 levels|5 difficulties)\b/i);
    expect(
      idleHtml.replace(
        /focus-visible:ring-\[#38BDF8\](?:\/(?:[1-9]\d|100)\b)?(?!\/)/g,
        "",
      ),
    ).not.toMatch(/#(?:38BDF8|7DD3FC)/i);
  });

  it("renders frameless SettingsScreen with Gameplay, Audio Sync Calibrate, Storage, and Privacy Policy (zero raw sliders or backend filler)", () => {
    const html = renderToStaticMarkup(
      createElement(SettingsScreen, {
        settings: {
          audioOffsetMs: 35,
          hapticsEnabled: true,
          scrollDirection: "down",
          scrollSpeed: 1.5,
        },
        storageBytes: 4 * 1024 * 1024,
        userSongCount: 2,
        clearingCache: false,
        onChangeOffset: () => {},
        onToggleHaptics: () => {},
        onChangeScrollDirection: () => {},
        onChangeScrollSpeed: () => {},
        onClearCache: () => {},
      }),
    );
    expect(html).toContain("Gameplay");
    expect(html).toContain(">Down<");
    expect(html).toContain(">Up<");
    expect(html).toContain("Scroll Speed");
    expect(html).toContain("1.5x");
    expect(html).toContain("−");
    expect(html).toContain("Vibration");
    expect(html).toContain('role="switch"');
    expect(html).toContain("Audio Sync");
    expect(html).toContain("+35 ms");
    expect(html).toContain(">Calibrate<");
    expect(html).toContain("Storage");
    expect(html).toContain("2 saved songs (4.0 MB)");
    expect(html).toContain("https://stepcov.net/privacy");
    expect(html).not.toContain("pt-safe-top");
    expect(html).not.toContain('type="range"');
    expect(html).not.toContain("aria-busy=");
    expect(html).toContain('role="group" aria-label="Scroll speed"');
    expect(html).toMatch(
      /<span\b(?=[^>]*\brole="status")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*>1\.5x<\/span>/,
    );
    expect(html).toMatch(
      /<p\b(?=[^>]*\brole="status")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*>\+35 ms<\/p>/,
    );
    expect(html).toMatch(
      /<button\b[^>]*role="switch"[^>]*aria-label="Toggle vibration"[^>]*><span aria-hidden="true"/,
    );
    expect(html).not.toMatch(/0\.25x steps|receptors|Daily Free Quota|Positive values|temporary export/i);

    const clearingHtml = renderToStaticMarkup(
      createElement(SettingsScreen, {
        settings: {
          audioOffsetMs: 35,
          hapticsEnabled: true,
          scrollDirection: "down",
          scrollSpeed: 1.5,
        },
        storageBytes: 4 * 1024 * 1024,
        userSongCount: 2,
        clearingCache: true,
        onChangeOffset: () => {},
        onToggleHaptics: () => {},
        onChangeScrollDirection: () => {},
        onChangeScrollSpeed: () => {},
        onClearCache: () => {},
      }),
    );
    const clearingBtn =
      clearingHtml.match(/<button\b[^>]*>Clearing…<\/button>/)?.[0] ?? "";
    expect(clearingBtn).toContain('disabled=""');
    expect(clearingBtn).toContain('aria-busy="true"');
    expect(clearingBtn).toContain("disabled:cursor-not-allowed");
  });

  it("enforces minimalist mobile copy hygiene and tactile back/exit affordance across all mobile screens", () => {
    const mobileSrc = path.resolve(process.cwd(), "src");
    const filesToCheck = [
      path.join(mobileSrc, "App.tsx"),
      path.join(mobileSrc, "services", "cloudApi.ts"),
      ...fs
        .readdirSync(path.join(mobileSrc, "hooks"))
        .filter((f) => f.endsWith(".ts") || f.endsWith(".tsx"))
        .map((f) => path.join(mobileSrc, "hooks", f)),
      ...fs
        .readdirSync(path.join(mobileSrc, "screens"))
        .filter((f) => f.endsWith(".tsx"))
        .map((f) => path.join(mobileSrc, "screens", f)),
    ];

    const forbidden: Array<[string, RegExp]> = [
      ["cloud GPU", /\bcloud GPU\b/i],
      ["cold starts", /\bcold starts?\b/i],
      ["ephemerally", /\bephemerally\b/i],
      ["storage permission", /\bstorage permission\b/i],
      ["system picker", /\bsystem picker\b/i],
      ["0.25x steps", /0\.25x steps/i],
      ["encoder delay", /\bencoder delay\b/i],
      ["Daily Free Quota", /\bDaily Free Quota\b/i],
      ["Positive values delay", /Positive values delay arrows/i],
      ["verification nonce", /\bverification nonce\b/i],
      ["Watch (Autoplay)", /Watch \(Autoplay\)/],
    ];

    for (const filePath of filesToCheck) {
      const raw = fs.readFileSync(filePath, "utf-8");
      const cleaned = raw
        .replace(/\{\/\*[\s\S]*?\*\/\}/g, "")
        .replace(/\/\*[\s\S]*?\*\//g, "")
        .replace(/^\s*\/\/.*$/gm, "");
      for (const [label, re] of forbidden) {
        expect(cleaned, `"${label}" leaked into ${path.basename(filePath)}`).not.toMatch(re);
      }
    }

    // PlayPauseOverlay Pause bottom button must be tactile bordered "<BackIcon /> Back to library" (never bare "Library")
    const playPauseSrc = fs.readFileSync(
      path.join(mobileSrc, "screens", "PlayPauseOverlay.tsx"),
      "utf-8",
    );
    expect(playPauseSrc).toContain("<span>Back to library</span>");
    expect(playPauseSrc).toContain("bg-[#0B0F18] border border-white/[0.1]");
    expect(playPauseSrc).not.toMatch(/>\s*Library\s*</);
  });

  it("renders PlayPauseOverlay in pause and options views with semantic aria-labelledby, boundary disabled steppers, and staged difficulty actions", () => {
    const pauseHtml = renderToStaticMarkup(
      createElement(PlayPauseOverlay, {
        songTitle: "Neon Pulse",
        activeDifficulty: "Hard",
        activeMeter: 9,
        autoplay: true,
        pauseView: "pause",
        scrollSpeed: 1.5,
        scrollDirection: "up",
        audioOffsetMs: 0,
        availableDifficulties: [
          { difficulty: "Medium", meter: 6 },
          { difficulty: "Hard", meter: 9 },
        ],
        stagedDifficulty: "Hard",
        onResume: () => {},
        onRestart: () => {},
        onOpenOptions: () => {},
        onCloseOptions: () => {},
        onSpeedStep: () => {},
        onDirectionChange: () => {},
        onOffsetStep: () => {},
        onStageDifficulty: () => {},
        onSelectDifficulty: () => {},
        onExitLibrary: () => {},
      }),
    );
    const pauseDialog = pauseHtml.match(
      /<div\b[^>]*role="dialog"[^>]*aria-modal="true"[^>]*aria-labelledby="([^"]+)"[^>]*>/,
    );
    expect(pauseDialog).not.toBeNull();
    expect(pauseHtml).toMatch(
      /<div\b[^>]*aria-hidden="true"[^>]*>Paused<\/div>/,
    );
    expect(pauseHtml).toContain(
      `<h2 id="${pauseDialog![1]}" class="text-[19px] font-semibold text-[#F8FAFC] leading-snug break-words"><span class="sr-only">Paused: </span>Neon Pulse</h2>`,
    );
    expect(pauseHtml).toContain("Autoplay");
    expect(pauseHtml).toContain("Resume");
    expect(pauseHtml).toContain("Restart");
    expect(pauseHtml).toContain("Options");
    expect(pauseHtml).toContain("Back to library");

    // Manual pause view omits the Autoplay pill.
    const pauseManualHtml = renderToStaticMarkup(
      createElement(PlayPauseOverlay, {
        songTitle: "Neon Pulse",
        activeDifficulty: "Hard",
        activeMeter: 9,
        autoplay: false,
        pauseView: "pause",
        scrollSpeed: 1.5,
        scrollDirection: "up",
        audioOffsetMs: 0,
        availableDifficulties: [{ difficulty: "Hard", meter: 9 }],
        stagedDifficulty: "Hard",
        onResume: () => {},
        onRestart: () => {},
        onOpenOptions: () => {},
        onCloseOptions: () => {},
        onSpeedStep: () => {},
        onDirectionChange: () => {},
        onOffsetStep: () => {},
        onStageDifficulty: () => {},
        onExitLibrary: () => {},
      }),
    );
    expect(pauseManualHtml).not.toContain("Autoplay");

    // Options view at min speed / max offset bounds with staged difficulty change
    // switches Back -> Cancel, Resume -> Apply & restart, and highlights Restarts song.
    const optionsHtml = renderToStaticMarkup(
      createElement(PlayPauseOverlay, {
        songTitle: "Neon Pulse",
        activeDifficulty: "Hard",
        activeMeter: 9,
        autoplay: false,
        pauseView: "options",
        scrollSpeed: MIN_SCROLL_SPEED,
        scrollDirection: "down",
        audioOffsetMs: MAX_AUDIO_OFFSET_MS,
        availableDifficulties: [
          { difficulty: "Medium", meter: 6 },
          { difficulty: "Hard", meter: 9 },
        ],
        stagedDifficulty: "Medium",
        onResume: () => {},
        onRestart: () => {},
        onOpenOptions: () => {},
        onCloseOptions: () => {},
        onSpeedStep: () => {},
        onDirectionChange: () => {},
        onOffsetStep: () => {},
        onStageDifficulty: () => {},
        onSelectDifficulty: () => {},
        onExitLibrary: () => {},
      }),
    );
    const optsDialog = optionsHtml.match(
      /<div\b[^>]*role="dialog"[^>]*aria-modal="true"[^>]*aria-labelledby="([^"]+)"[^>]*>/,
    );
    expect(optsDialog).not.toBeNull();
    expect(optionsHtml).toContain(
      `<h2 id="${optsDialog![1]}" class="text-center text-[15px] font-semibold text-[#F8FAFC] whitespace-nowrap">Options</h2>`,
    );
    expect(optionsHtml).toContain("grid-cols-[1fr_auto_1fr]");
    expect(optionsHtml).toMatch(
      /<button\b[^>]*aria-label="Decrease scroll speed"[^>]*disabled=""[^>]*>/,
    );
    expect(optionsHtml).not.toMatch(
      /<button\b[^>]*aria-label="Increase scroll speed"[^>]*disabled=""[^>]*>/,
    );
    expect(optionsHtml).toMatch(
      /<button\b[^>]*aria-label="Increase audio sync"[^>]*disabled=""[^>]*>/,
    );
    expect(optionsHtml).not.toMatch(
      /<button\b[^>]*aria-label="Decrease audio sync"[^>]*disabled=""[^>]*>/,
    );
    expect(optionsHtml).toMatch(
      /<button\b[^>]*aria-pressed="false"[^>]*>.*?<span>Up<\/span><\/button>/,
    );
    expect(optionsHtml).toMatch(
      /<button\b[^>]*aria-pressed="true"[^>]*>.*?<span>Down<\/span><\/button>/,
    );
    expect(optionsHtml).toContain(
      '<div class="text-[12px] leading-snug text-[#FBBF24] font-medium">Restarts song</div>',
    );
    const speedGroupBlock =
      optionsHtml.match(
        /<div\b[^>]*role="group"[^>]*aria-label="Scroll speed"[^>]*>[\s\S]*?<\/div>/,
      )?.[0] ?? "";
    expect(speedGroupBlock).toMatch(
      /<span\b(?=[^>]*\brole="status")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*>0\.5x<\/span>/,
    );
    const syncGroupBlock =
      optionsHtml.match(
        /<div\b[^>]*role="group"[^>]*aria-label="Audio sync"[^>]*>[\s\S]*?<\/div>/,
      )?.[0] ?? "";
    expect(syncGroupBlock).toMatch(
      /<span\b(?=[^>]*\brole="status")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*>\+250 ms<\/span>/,
    );
    expect(
      optionsHtml.match(
        /<span\b(?=[^>]*\brole="status")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*>[^<]+<\/span>/g,
      )?.length,
    ).toBe(2);
    expect(optionsHtml).toContain("<span>Cancel</span>");
    expect(optionsHtml).toContain("Apply &amp; restart");

    // Opposite bounds (max speed / min offset), unchanged difficulty, and single-chart song
    // render Back + Resume, flip Direction aria-pressed, and omit Difficulty section.
    const optionsMaxCleanHtml = renderToStaticMarkup(
      createElement(PlayPauseOverlay, {
        songTitle: "Neon Pulse",
        activeDifficulty: "Hard",
        activeMeter: 9,
        autoplay: false,
        pauseView: "options",
        scrollSpeed: MAX_SCROLL_SPEED,
        scrollDirection: "up",
        audioOffsetMs: MIN_AUDIO_OFFSET_MS,
        availableDifficulties: [{ difficulty: "Hard", meter: 9 }],
        stagedDifficulty: "Hard",
        onResume: () => {},
        onRestart: () => {},
        onOpenOptions: () => {},
        onCloseOptions: () => {},
        onSpeedStep: () => {},
        onDirectionChange: () => {},
        onOffsetStep: () => {},
        onStageDifficulty: () => {},
        onSelectDifficulty: () => {},
        onExitLibrary: () => {},
      }),
    );
    expect(optionsMaxCleanHtml).toMatch(
      /<button\b[^>]*aria-label="Increase scroll speed"[^>]*disabled=""[^>]*>/,
    );
    expect(optionsMaxCleanHtml).toMatch(
      /<button\b[^>]*aria-label="Decrease audio sync"[^>]*disabled=""[^>]*>/,
    );
    expect(optionsMaxCleanHtml).toMatch(
      /<button\b[^>]*aria-pressed="true"[^>]*>.*?<span>Up<\/span><\/button>/,
    );
    expect(optionsMaxCleanHtml).toMatch(
      /<button\b[^>]*aria-pressed="false"[^>]*>.*?<span>Down<\/span><\/button>/,
    );
    expect(optionsMaxCleanHtml).toContain("<span>Back</span>");
    expect(optionsMaxCleanHtml).toContain(">Resume</button>");
    expect(optionsMaxCleanHtml).not.toContain("Restarts song");
    expect(optionsMaxCleanHtml).not.toContain("Apply &amp; restart");
  });
});
