import { describe, expect, it } from "vitest";
import {
  LibraryStore,
  loadStarterLibrarySongs,
  personalBestKey,
  resolveJacketExt,
  shouldReplacePersonalBest,
  type SongFileStorageAdapter,
} from "../src/services/libraryStore";
import type { PreferencesAdapter } from "../src/services/settingsStore";

const SAMPLE_SM = `#TITLE:Neon Pulse;
#ARTIST:Test;
#MUSIC:song.mp3;
#OFFSET:0;
#BPMS:0.000=128.000;
#NOTES:
     dance-single:
     :
     Easy:
     3:
     0,0,0,0,0:
1000
0000
0000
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
;
`;

function createMemoryAdapters(): {
  prefs: PreferencesAdapter;
  files: SongFileStorageAdapter;
  rawFiles: Map<string, Uint8Array | string>;
} {
  const prefMap = new Map<string, string>();
  const rawFiles = new Map<string, Uint8Array | string>();

  const prefs: PreferencesAdapter = {
    async get(key) {
      return prefMap.get(key) ?? null;
    },
    async set(key, value) {
      prefMap.set(key, value);
    },
    async remove(key) {
      prefMap.delete(key);
    },
  };

  const files: SongFileStorageAdapter = {
    async writeBinary(relPath, bytes) {
      rawFiles.set(relPath, new Uint8Array(bytes));
      return `mem://${relPath}`;
    },
    async readBinary(relPath) {
      const val = rawFiles.get(relPath);
      return val instanceof Uint8Array ? val : null;
    },
    async writeText(relPath, text) {
      rawFiles.set(relPath, text);
      return `mem://${relPath}`;
    },
    async readText(relPath) {
      const val = rawFiles.get(relPath);
      return typeof val === "string" ? val : null;
    },
    async getPlayableUrl(relPath) {
      return `https://localhost/_capacitor_file_/${relPath}`;
    },
    async moveFile(fromRelPath, toRelPath) {
      const val = rawFiles.get(fromRelPath);
      if (!(val instanceof Uint8Array)) {
        throw new Error(`Missing source: ${fromRelPath}`);
      }
      rawFiles.set(toRelPath, val);
      rawFiles.delete(fromRelPath);
      return `mem://${toRelPath}`;
    },
    async fileExists(relPath) {
      return rawFiles.has(relPath);
    },
    async deleteDir(relDir) {
      const prefix = `${relDir}/`;
      for (const k of Array.from(rawFiles.keys())) {
        if (k.startsWith(prefix)) rawFiles.delete(k);
      }
    },
    async deleteFile(relPath) {
      rawFiles.delete(relPath);
    },
    async clearCache() {},
  };

  return { prefs, files, rawFiles };
}

describe("libraryStore", () => {
  it("saves generated song assets, loads playable metadata, and deletes cleanly", async () => {
    const { prefs, files, rawFiles } = createMemoryAdapters();
    const store = new LibraryStore(prefs, files);

    const saved = await store.saveGeneratedSong({
      id: "song-1",
      title: "Neon Pulse",
      smText: SAMPLE_SM,
      audioBytes: new Uint8Array([10, 20, 30, 40]),
      audioFilename: "neon.mp3",
      audioMimeType: "audio/mpeg",
      bannerData: new Uint8Array([1, 2, 3]),
      backgroundData: new Uint8Array([4, 5, 6]),
      createdAt: 1000,
    });

    expect(saved.bpm).toBe(128);
    expect(saved.difficulties).toEqual([
      { difficulty: "Easy", meter: 3 },
      { difficulty: "Hard", meter: 8 },
    ]);
    expect(rawFiles.has("songs/song-1/audio.mp3")).toBe(true);
    expect(rawFiles.has("songs/song-1/chart.sm")).toBe(true);
    expect(rawFiles.has("songs/song-1/banner.png")).toBe(true);
    expect(rawFiles.has("songs/song-1/background.png")).toBe(true);
    expect(await store.getStorageUsageBytes()).toBe(4);

    const playable = await store.loadUserSongForPlay(saved);
    expect(playable?.title).toBe("Neon Pulse");
    expect(playable?.audioUrl).toContain("songs/song-1/audio.mp3");
    expect(playable?.bannerUrl).toContain("songs/song-1/banner.png");

    await store.recordPersonalBest({
      songId: "song-1",
      difficulty: "Hard",
      accuracyPct: 92.4,
      grade: "A",
      maxCombo: 44,
    });
    expect((await store.getAllPersonalBests())[personalBestKey("song-1", "Hard")]).toBeDefined();

    await store.deleteUserSong("song-1");
    expect(await store.listUserSongsMeta()).toEqual([]);
    expect(rawFiles.size).toBe(0);
    expect(await store.getAllPersonalBests()).toEqual({});
  });

  it("updates personal best only when accuracy improves or combo breaks a tie", async () => {
    const { prefs, files } = createMemoryAdapters();
    const store = new LibraryStore(prefs, files);

    expect(shouldReplacePersonalBest(undefined, { accuracyPct: 80, maxCombo: 10 })).toBe(true);

    const first = await store.recordPersonalBest({
      songId: "s",
      difficulty: "Medium",
      accuracyPct: 88.2,
      grade: "A",
      maxCombo: 30,
      updatedAt: 100,
    });
    expect(first.updated).toBe(true);

    const worse = await store.recordPersonalBest({
      songId: "s",
      difficulty: "Medium",
      accuracyPct: 85.0,
      grade: "B",
      maxCombo: 90,
      updatedAt: 200,
    });
    expect(worse.updated).toBe(false);
    expect(worse.best.bestAccuracy).toBe(88.2);

    const tieBetterCombo = await store.recordPersonalBest({
      songId: "s",
      difficulty: "Medium",
      accuracyPct: 88.2,
      grade: "A",
      maxCombo: 42,
      updatedAt: 300,
    });
    expect(tieBetterCombo.updated).toBe(true);
    expect(tieBetterCombo.best.bestMaxCombo).toBe(42);
  });

  it("derives sanitized jacket extensions from jacketFilename allowlist", async () => {
    expect(resolveJacketExt("cover.JPG")).toBe(".jpg");
    expect(resolveJacketExt("art.jpeg")).toBe(".jpeg");
    expect(resolveJacketExt("thumb.webp")).toBe(".webp");
    expect(resolveJacketExt("jacket.png")).toBe(".png");
    expect(resolveJacketExt("bad.svg")).toBe(".png");
    expect(resolveJacketExt("noext")).toBe(".png");
    expect(resolveJacketExt("../weird.exe")).toBe(".png");
    expect(resolveJacketExt(undefined)).toBe(".png");

    const { prefs, files, rawFiles } = createMemoryAdapters();
    const store = new LibraryStore(prefs, files);

    const saved = await store.saveGeneratedSong({
      id: "song-jpg",
      title: "JPEG Cover",
      smText: SAMPLE_SM,
      audioBytes: new Uint8Array([1, 2, 3]),
      audioFilename: "cover.mp3",
      audioMimeType: "audio/mpeg",
      jacketData: new Uint8Array([0xff, 0xd8, 0xff]),
      jacketFilename: "Album_Cover.JPG",
      createdAt: 2000,
    });

    expect(rawFiles.has("songs/song-jpg/jacket.jpg")).toBe(true);
    expect(rawFiles.has("songs/song-jpg/jacket.png")).toBe(false);

    const playable = await store.loadUserSongForPlay(saved);
    expect(playable?.jacketUrl).toContain("songs/song-jpg/jacket.jpg");
    const blobs = await store.loadUserSongExportBlobs("song-jpg");
    expect(blobs.jacketBytes).toEqual(new Uint8Array([0xff, 0xd8, 0xff]));
  });

  it("moves staged audio via moveFile without reading or rewriting audio bytes", async () => {
    const { prefs, files, rawFiles } = createMemoryAdapters();
    const moveCalls: Array<[string, string]> = [];
    const readBinaryCalls: string[] = [];
    const writeBinaryCalls: string[] = [];
    const trackedFiles: SongFileStorageAdapter = {
      ...files,
      async moveFile(fromRelPath, toRelPath) {
        moveCalls.push([fromRelPath, toRelPath]);
        return files.moveFile(fromRelPath, toRelPath);
      },
      async readBinary(relPath) {
        readBinaryCalls.push(relPath);
        return files.readBinary(relPath);
      },
      async writeBinary(relPath, bytes, mimeType) {
        writeBinaryCalls.push(relPath);
        return files.writeBinary(relPath, bytes, mimeType);
      },
    };
    const store = new LibraryStore(prefs, trackedFiles);
    await store.savePendingAudio("stage-1", new Uint8Array([9, 8, 7, 6, 5]), "m4a");
    writeBinaryCalls.length = 0;

    const saved = await store.saveGeneratedSong({
      id: "song-moved",
      title: "Moved Track",
      smText: SAMPLE_SM,
      audioSourcePath: "pending/stage-1.m4a",
      audioSizeBytes: 5,
      audioFilename: "moved.m4a",
      audioMimeType: "audio/mp4",
      createdAt: 3000,
    });

    expect(moveCalls).toEqual([["pending/stage-1.m4a", "songs/song-moved/audio.m4a"]]);
    expect(readBinaryCalls).toEqual([]);
    expect(writeBinaryCalls).toEqual([]);
    expect(rawFiles.has("pending/stage-1.m4a")).toBe(false);
    expect(rawFiles.has("songs/song-moved/audio.m4a")).toBe(true);
    expect(saved.audioSizeBytes).toBe(5);
  });

  it("maps optional starter jacketUrl via resolveSampleAssetUrl", async () => {
    const mockFetch = async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "./samples/credits.json") {
        return new Response(
          JSON.stringify([
            {
              id: "with-jacket",
              title: "With Jacket",
              genre: "Synthwave",
              bpm: 128,
              durationSec: 45,
              audioUrl: "/samples/with-jacket.mp3",
              smUrl: "/samples/with-jacket.sm",
              bannerUrl: "/samples/with-jacket-banner.png",
              backgroundUrl: "/samples/with-jacket-bg.png",
              jacketUrl: "/samples/with-jacket-jacket.png",
              license: "CC0",
            },
            {
              id: "no-jacket",
              title: "No Jacket",
              genre: "Dance",
              bpm: 128,
              durationSec: 45,
              audioUrl: "/samples/no-jacket.mp3",
              smUrl: "/samples/no-jacket.sm",
              bannerUrl: "/samples/no-jacket-banner.png",
              backgroundUrl: "/samples/no-jacket-bg.png",
              license: "CC0",
            },
          ]),
          { status: 200 },
        );
      }
      return new Response(SAMPLE_SM, { status: 200 });
    };

    const songs = await loadStarterLibrarySongs(mockFetch as typeof fetch);
    expect(songs).toHaveLength(2);
    expect(songs[0].jacketUrl).toBe("./samples/with-jacket-jacket.png");
    expect(songs[1].jacketUrl).toBeUndefined();
  });

  it("applies custom title/subtitle/jacket during saveGeneratedSong and rewrites chart.sm", async () => {
    const { prefs, files, rawFiles } = createMemoryAdapters();
    const store = new LibraryStore(prefs, files);

    const saved = await store.saveGeneratedSong({
      id: "song-custom",
      title: "Raw Filename",
      customTitle: "My; Custom Title",
      customSubtitle: "Bedroom Studio",
      smText: SAMPLE_SM,
      audioBytes: new Uint8Array([1, 2, 3]),
      audioFilename: "raw.mp3",
      audioMimeType: "audio/mpeg",
      jacketData: new Uint8Array([1, 1, 1]),
      jacketFilename: "auto.png",
      customJacketBytes: new Uint8Array([9, 9, 9]),
      customJacketFilename: "photo.webp",
      createdAt: 4000,
    });

    expect(saved.title).toBe("My Custom Title");
    expect(saved.artist).toBe("Bedroom Studio");
    expect(saved.jacketFilename).toBe("photo.webp");
    expect(rawFiles.has("songs/song-custom/jacket.webp")).toBe(true);
    expect(rawFiles.has("songs/song-custom/jacket.png")).toBe(false);

    const smText = String(rawFiles.get("songs/song-custom/chart.sm"));
    expect(smText).toContain("#TITLE:My Custom Title;");
    expect(smText).toContain("#ARTIST:Bedroom Studio;");

    const playable = await store.loadUserSongForPlay(saved);
    expect(playable?.subtitle).toBe("Bedroom Studio");
  });

  it("updates user song metadata, offset, and jacket while preserving audio and personal bests", async () => {
    const { prefs, files, rawFiles } = createMemoryAdapters();
    const store = new LibraryStore(prefs, files);

    await store.saveGeneratedSong({
      id: "song-edit",
      title: "Before Edit",
      smText: SAMPLE_SM,
      audioBytes: new Uint8Array([5, 6, 7, 8]),
      audioFilename: "edit.mp3",
      audioMimeType: "audio/mpeg",
      jacketData: new Uint8Array([1, 2, 3]),
      jacketFilename: "jacket.png",
      createdAt: 5000,
    });

    await store.recordPersonalBest({
      songId: "song-edit",
      difficulty: "Hard",
      accuracyPct: 95.5,
      grade: "S",
      maxCombo: 100,
    });

    const updated = await store.updateUserSong("song-edit", {
      title: "After Edit",
      subtitle: "Indie Artist",
      offsetSec: 0.035,
      customJacketBytes: new Uint8Array([0xff, 0xd8, 0xff]),
      customJacketFilename: "new-cover.jpg",
    });

    expect(updated?.title).toBe("After Edit");
    expect(updated?.artist).toBe("Indie Artist");
    expect(updated?.hasJacket).toBe(true);
    expect(updated?.jacketFilename).toBe("new-cover.jpg");

    // Old .png jacket deleted when extension changed to .jpg
    expect(rawFiles.has("songs/song-edit/jacket.png")).toBe(false);
    expect(rawFiles.has("songs/song-edit/jacket.jpg")).toBe(true);
    // Audio preserved
    expect(rawFiles.get("songs/song-edit/audio.mp3")).toEqual(new Uint8Array([5, 6, 7, 8]));
    // chart.sm rewritten accurately
    const updatedSm = String(rawFiles.get("songs/song-edit/chart.sm"));
    expect(updatedSm).toContain("#TITLE:After Edit;");
    expect(updatedSm).toContain("#ARTIST:Indie Artist;");
    expect(updatedSm).toContain("#OFFSET:0.035;");
    expect(updatedSm).toContain("#BPMS:0.000=128.000;");
    // Personal bests preserved
    expect((await store.getAllPersonalBests())[personalBestKey("song-edit", "Hard")]?.bestAccuracy).toBe(95.5);
    // Returns null for unknown song
    expect(await store.updateUserSong("missing-id", { title: "Nope" })).toBeNull();
  });

  it("clears personal bests for a single song without affecting other songs", async () => {
    const { prefs, files } = createMemoryAdapters();
    const store = new LibraryStore(prefs, files);

    await store.recordPersonalBest({
      songId: "song-a",
      difficulty: "Easy",
      accuracyPct: 90,
      grade: "A",
      maxCombo: 20,
    });
    await store.recordPersonalBest({
      songId: "song-a",
      difficulty: "Hard",
      accuracyPct: 96,
      grade: "S",
      maxCombo: 50,
    });
    await store.recordPersonalBest({
      songId: "song-b",
      difficulty: "Hard",
      accuracyPct: 99,
      grade: "S",
      maxCombo: 70,
    });

    await store.clearPersonalBestsForSong("song-a");
    const remaining = await store.getAllPersonalBests();
    expect(remaining[personalBestKey("song-a", "Easy")]).toBeUndefined();
    expect(remaining[personalBestKey("song-a", "Hard")]).toBeUndefined();
    expect(remaining[personalBestKey("song-b", "Hard")]?.bestAccuracy).toBe(99);
  });

  it("loads saved M4A songs with standard audio/mp4 MIME and rejects corrupted array personal bests", async () => {
    const { prefs, files } = createMemoryAdapters();
    const playableCalls: Array<{ relPath: string; mimeType?: string }> = [];
    const trackedFiles: SongFileStorageAdapter = {
      ...files,
      async getPlayableUrl(relPath, mimeType) {
        playableCalls.push({ relPath, mimeType });
        return files.getPlayableUrl(relPath, mimeType);
      },
    };
    const store = new LibraryStore(prefs, trackedFiles);
    const saved = await store.saveGeneratedSong({
      id: "song-m4a",
      title: "M4A Groove",
      smText: SAMPLE_SM,
      audioBytes: new Uint8Array([1, 2, 3, 4]),
      audioFilename: "groove.m4a",
      audioMimeType: "audio/mp4",
      createdAt: 3000,
    });

    await store.loadUserSongForPlay(saved);
    expect(playableCalls).toContainEqual({
      relPath: "songs/song-m4a/audio.m4a",
      mimeType: "audio/mp4",
    });

    await prefs.set("sc_mobile_best_scores_v1", "[]");
    expect(await store.getAllPersonalBests()).toEqual({});
  });
});
