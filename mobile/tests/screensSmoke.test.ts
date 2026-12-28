import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { BottomNav } from "../src/components/BottomNav";
import { GenerateScreen } from "../src/screens/GenerateScreen";
import { LibraryScreen } from "../src/screens/LibraryScreen";
import {
  PlayAlongScreen,
  RESUME_COUNTDOWN_SEC,
  START_COUNTDOWN_SEC,
  computeCountdownStep,
} from "../src/screens/PlayAlongScreen";
import { PlayResultsView } from "../src/screens/PlayResultsView";
import { SettingsScreen } from "../src/screens/SettingsScreen";
import { SongPrepSheet } from "../src/screens/SongPrepSheet";
import type { LibrarySong } from "../src/types/song";

const MINI_SM = `#TITLE:Test Beat;
#OFFSET:0.000;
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
    expect(html).toContain("Generate");
    expect(html).toContain("Settings");
    expect(html).toContain('aria-current="page"');
    expect(html).toContain("Generation in progress");
  });

  it("renders LibraryScreen with starter zoom crop, saved songs, and personal best", () => {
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
        exportingSongId: null,
        onPlaySong: () => {},
        onExportSong: () => {},
        onDeleteSong: () => {},
        onGoToGenerate: () => {},
      }),
    );
    expect(html).toContain("Saved Songs");
    expect(html).toContain("Starter Tracks");
    expect(html).toContain("My Saved Track");
    expect(html).toContain("Cyberpunk Moonlight");
    expect(html).toContain("S 96%");
    expect(html).toContain("Delete My Saved Track");
    expect(html).not.toContain("Delete Cyberpunk Moonlight");
    // Square thumbnails prefer jacketUrl > backgroundUrl > bannerUrl and crop *-bg.png footer sliver
    expect(html).toContain('src="./samples/cyberpunk-moonlight-bg.png"');
    expect(html).toContain("scale-[1.28]");
    expect(html).not.toContain('src="./samples/cyberpunk-moonlight-banner.png"');
    expect(html).toContain('src="file:///songs/user-1/jacket.jpg"');
    expect(html).not.toContain('src="file:///songs/user-1/banner.png"');
  });

  it("renders SongPrepSheet with difficulties, note counts, personal bests, options, and PLAY", () => {
    const html = renderToStaticMarkup(
      createElement(SongPrepSheet, {
        song: SAMPLE_SONGS[0],
        personalBests: {
          "starter-1::Hard": {
            bestAccuracy: 99.1,
            bestGrade: "S",
            bestMaxCombo: 210,
            updatedAt: 1,
          },
        },
        defaultScrollSpeed: 1.25,
        defaultScrollDirection: "down",
        onBack: () => {},
        onPlay: () => {},
      }),
    );
    expect(html).toContain("Cyberpunk Moonlight");
    expect(html).toContain("Easy");
    expect(html).toContain("Lv 3");
    expect(html).toContain("4 notes");
    expect(html).toContain("Not played");
    expect(html).toContain("Hard");
    expect(html).toContain("Lv 8");
    expect(html).toContain("6 notes");
    expect(html).toContain("S · 99.1%");
    expect(html).toContain("Downscroll");
    expect(html).toContain("Upscroll");
    expect(html).toContain("1.25x");
    expect(html).toContain("Autoplay (Watch)");
    expect(html).toContain("PLAY");
    expect(html).toContain("absolute inset-0");
    expect(html).not.toContain("fixed inset-0");
  });

  it("renders PlayAlongScreen with minimal immersive HUD and zero web toolbars", () => {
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
    expect(html).toContain("HARD · 8");
    expect(html).toContain("Cyberpunk Moonlight");
    expect(html).toContain("leading-snug");
    expect(html).toContain("GET READY");
    expect(html).toContain(">3<");
    expect(html).toContain("100.0%");
    expect(html).toContain('role="progressbar"');
    expect(html).toContain("absolute inset-0");
    // Ensure zero web previewer chrome leaked in
    expect(html).not.toContain("fixed inset-0");
    expect(html).not.toContain("<select");
    expect(html).not.toContain("Start Play Along");
    expect(html).not.toContain("Mute");
  });

  it("computes crisp 3-2-1 countdown steps for start and resume countdowns", () => {
    expect(START_COUNTDOWN_SEC).toBe(2.4);
    expect(RESUME_COUNTDOWN_SEC).toBe(2.1);
    expect(computeCountdownStep(2.4, 2.4)).toBe(3);
    expect(computeCountdownStep(1.61, 2.4)).toBe(3);
    expect(computeCountdownStep(1.6, 2.4)).toBe(2);
    expect(computeCountdownStep(0.81, 2.4)).toBe(2);
    expect(computeCountdownStep(0.8, 2.4)).toBe(1);
    expect(computeCountdownStep(0.01, 2.4)).toBe(1);
    expect(computeCountdownStep(0, 2.4)).toBe(1);
    expect(computeCountdownStep(-0.5, 2.4)).toBe(1);
    expect(computeCountdownStep(Number.NaN, 2.4)).toBe(1);
    expect(computeCountdownStep(5.0, 2.4)).toBe(3);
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
        exportingSongId: null,
        onPlaySong: () => {},
        onExportSong: () => {},
        onDeleteSong: () => {},
        onGoToGenerate: () => {},
      }),
    );
    expect(html).toContain('src="./samples/cyberpunk-moonlight-jacket.png"');
    expect(html).toContain("scale-100");
    expect(html).not.toContain("scale-[1.28]");
    expect(html).not.toContain('src="./samples/cyberpunk-moonlight-bg.png"');
  });

  it("renders PlayResultsView with grade, badges, breakdown, calibration CTA, and actions", () => {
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
        onApplySuggestedOffset: () => {},
        onPlayAgain: () => {},
        onExportSm: () => {},
        onExitLibrary: () => {},
      }),
    );
    expect(html).toContain("97.9%");
    expect(html).toContain("FULL COMBO");
    expect(html).toContain("NEW BEST");
    expect(html).toContain("MARVELOUS");
    expect(html).toContain("OK 4");
    expect(html).toContain("NG 0");
    expect(html).toContain("Apply +42 ms Calibration");
    expect(html).toContain("Play Again");
    expect(html).toContain("Export .sm");
    expect(html).toContain("Library");
  });

  it("hides calibration button on PlayResultsView when meanOffsetMs is within 15ms", () => {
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
          earlyCount: 2,
          lateCount: 3,
          meanOffsetMs: 8,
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
        onApplySuggestedOffset: () => {},
        onPlayAgain: () => {},
        onExportSm: () => {},
        onExitLibrary: () => {},
      }),
    );
    expect(html).not.toContain("Calibration");
  });

  it("renders GenerateScreen with pending-job resume banner and quota/privacy copy", () => {
    const html = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "idle",
        selectedAudio: null,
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
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(html).toContain("Unfinished chart ready to resume");
    expect(html).toContain("Pending Track");
    expect(html).toContain("Select Audio File");
    expect(html).toContain("No storage permission is required");
  });

  it("renders SettingsScreen with Gameplay card, audio offset, haptics switch, storage, and Privacy Policy link", () => {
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
    expect(html).toContain("Downscroll");
    expect(html).toContain("Upscroll");
    expect(html).toContain("1.5x");
    expect(html).toContain("+35 ms");
    expect(html).toContain('role="switch"');
    expect(html).toContain("2 saved songs (4.0 MB)");
    expect(html).toContain("https://stepcov.net/privacy");
  });
});
