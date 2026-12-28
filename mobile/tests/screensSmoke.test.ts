import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { BottomNav } from "../src/components/BottomNav";
import { GenerateScreen } from "../src/screens/GenerateScreen";
import { LibraryScreen } from "../src/screens/LibraryScreen";
import { SettingsScreen } from "../src/screens/SettingsScreen";
import type { LibrarySong } from "../src/types/song";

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
    smText: "",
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
    smText: "",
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

  it("renders LibraryScreen with starter tracks, saved songs, and personal best", () => {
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
    // Square thumbnails prefer jacketUrl > backgroundUrl > bannerUrl (never clip banner text)
    expect(html).toContain('src="./samples/cyberpunk-moonlight-bg.png"');
    expect(html).not.toContain('src="./samples/cyberpunk-moonlight-banner.png"');
    expect(html).toContain('src="file:///songs/user-1/jacket.jpg"');
    expect(html).not.toContain('src="file:///songs/user-1/banner.png"');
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

  it("renders SettingsScreen with audio offset, haptics switch, storage, and Privacy Policy link", () => {
    const html = renderToStaticMarkup(
      createElement(SettingsScreen, {
        settings: { audioOffsetMs: 35, hapticsEnabled: true },
        storageBytes: 4 * 1024 * 1024,
        userSongCount: 2,
        clearingCache: false,
        onChangeOffset: () => {},
        onToggleHaptics: () => {},
        onClearCache: () => {},
      }),
    );
    expect(html).toContain("+35 ms");
    expect(html).toContain('role="switch"');
    expect(html).toContain("2 saved songs (4.0 MB)");
    expect(html).toContain("https://stepcov.net/privacy");
  });
});
