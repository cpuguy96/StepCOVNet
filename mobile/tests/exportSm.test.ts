import JSZip from "jszip";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const mockShare = vi.fn();
const mockWriteFile = vi.fn(async () => ({ uri: "file:///cache/test.zip" }));
const mockLoadUserSongExportBlobs = vi.fn(async () => ({
  audioBytes: new Uint8Array([1, 2, 3, 4]),
  bannerBytes: null,
  backgroundBytes: null,
  jacketBytes: null,
}));
let lastWrittenZipBytes: Uint8Array | null = null;

vi.mock("@capacitor/core", () => ({
  Capacitor: {
    isNativePlatform: () => true,
  },
}));

vi.mock("@capacitor/filesystem", () => ({
  Directory: { Cache: "CACHE", Data: "DATA" },
  Filesystem: {
    writeFile: (...args: unknown[]) => mockWriteFile(...(args as [])),
  },
}));

vi.mock("@capacitor/share", () => ({
  Share: {
    share: (...args: unknown[]) => mockShare(...(args as [])),
  },
}));

vi.mock("../src/services/libraryStore", () => ({
  uint8ArrayToBase64: (bytes: Uint8Array) => {
    lastWrittenZipBytes = bytes;
    return Buffer.from(bytes).toString("base64");
  },
  libraryStore: {
    loadUserSongExportBlobs: (...args: unknown[]) =>
      mockLoadUserSongExportBlobs(...(args as [])),
  },
}));

import { exportSongAsSmZip, isShareCanceledError } from "../src/services/exportSm";
import type { LibrarySong } from "../src/types/song";

const SONG: LibrarySong = {
  id: "song-1",
  title: "Test Song",
  subtitle: "Saved offline",
  bpm: 120,
  durationSec: 60,
  isStarter: false,
  audioUrl: "file:///audio.mp3",
  audioFilename: "test.mp3",
  difficulties: [],
  smText: "#TITLE:Test Song;\n#BPMS:0.000=120.000;",
};

const STARTER_SONG: LibrarySong = {
  id: "fight-for-future",
  title: "Fight for Better Future",
  subtitle: "Rock / Metal",
  bpm: 155,
  durationSec: 48,
  isStarter: true,
  audioUrl: "./samples/fight-for-future.mp3",
  audioFilename: "fight-for-future.mp3",
  bannerUrl: "./samples/fight-for-future-banner.png",
  backgroundUrl: "./samples/fight-for-future-bg.png",
  jacketUrl: "./samples/fight-for-future-jacket.png",
  difficulties: [],
  smText: "#TITLE:Fight for Better Future;\n#BPMS:0.000=155.000;",
};

describe("exportSm", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    lastWrittenZipBytes = null;
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("identifies user-cancelled share errors accurately", () => {
    expect(isShareCanceledError(new Error("Share canceled"))).toBe(true);
    expect(isShareCanceledError(new Error("Share cancelled by user"))).toBe(true);
    const abort = new Error("Aborted");
    abort.name = "AbortError";
    expect(isShareCanceledError(abort)).toBe(true);
    expect(isShareCanceledError(new Error("Disk full"))).toBe(false);
    expect(isShareCanceledError(null)).toBe(false);
  });

  it("returns null cleanly when native share sheet is canceled", async () => {
    mockShare.mockRejectedValueOnce(new Error("Share canceled"));
    const result = await exportSongAsSmZip(SONG);
    expect(result).toBeNull();
    expect(mockShare).toHaveBeenCalledTimes(1);
  });

  it("rethrows non-cancel share errors", async () => {
    mockShare.mockRejectedValueOnce(new Error("No share target available"));
    await expect(exportSongAsSmZip(SONG)).rejects.toThrow("No share target available");
  });

  it("returns zip filename on successful native share with plain-English dialog title", async () => {
    mockShare.mockResolvedValueOnce({ activityType: "test" });
    const result = await exportSongAsSmZip(SONG);
    expect(result).toMatch(/\.zip$/);
    expect(mockShare).toHaveBeenCalledWith(
      expect.objectContaining({
        dialogTitle: "Export Chart (.zip)",
      }),
    );
  });

  it("exports starter tracks with audio, banner, background, and jacket art in the .sm ZIP", async () => {
    const assetBytes: Record<string, Uint8Array> = {
      "./samples/fight-for-future.mp3": new Uint8Array([0x49, 0x44, 0x33, 0x03]),
      "./samples/fight-for-future-banner.png": new Uint8Array([0x89, 0x50, 0x4e, 0x47, 1]),
      "./samples/fight-for-future-bg.png": new Uint8Array([0x89, 0x50, 0x4e, 0x47, 2]),
      "./samples/fight-for-future-jacket.png": new Uint8Array([0x89, 0x50, 0x4e, 0x47, 3]),
    };
    const fetchMock = vi.fn(async (url: string) => {
      const payload = assetBytes[url];
      if (!payload) return { ok: false, arrayBuffer: async () => new ArrayBuffer(0) };
      return {
        ok: true,
        arrayBuffer: async () => payload.buffer.slice(payload.byteOffset, payload.byteOffset + payload.byteLength),
      };
    });
    vi.stubGlobal("fetch", fetchMock);
    mockShare.mockResolvedValueOnce({ activityType: "test" });

    const filename = await exportSongAsSmZip(STARTER_SONG);
    expect(filename).toBe("Fight for Better Future.zip");
    expect(fetchMock).toHaveBeenCalledWith("./samples/fight-for-future-jacket.png");
    expect(lastWrittenZipBytes).not.toBeNull();

    const zip = await JSZip.loadAsync(lastWrittenZipBytes!);
    const entries = Object.keys(zip.files).sort();
    expect(entries).toContain("Fight for Better Future/Fight for Better Future.sm");
    expect(entries).toContain("Fight for Better Future/Fight for Better Future.mp3");
    expect(entries).toContain("Fight for Better Future/banner.png");
    expect(entries).toContain("Fight for Better Future/bg.png");
    expect(entries).toContain("Fight for Better Future/jacket.png");

    const smOut = await zip
      .file("Fight for Better Future/Fight for Better Future.sm")!
      .async("string");
    expect(smOut).toContain("#JACKET:jacket.png;");
    expect(smOut).toContain("#BANNER:banner.png;");
    expect(smOut).toContain("#BACKGROUND:bg.png;");
  });

  it("omits empty-body optional art responses from starter .sm ZIP exports", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith(".mp3")) {
        const mp3 = new Uint8Array([0x49, 0x44, 0x33, 0x03]);
        return { ok: true, arrayBuffer: async () => mp3.buffer };
      }
      return { ok: true, arrayBuffer: async () => new ArrayBuffer(0) };
    });
    vi.stubGlobal("fetch", fetchMock);
    mockShare.mockResolvedValueOnce({ activityType: "test" });

    const filename = await exportSongAsSmZip(STARTER_SONG);
    expect(filename).toBe("Fight for Better Future.zip");
    const zip = await JSZip.loadAsync(lastWrittenZipBytes!);
    expect(Object.keys(zip.files)).not.toContain("Fight for Better Future/jacket.png");
    expect(Object.keys(zip.files)).not.toContain("Fight for Better Future/banner.png");
    expect(Object.keys(zip.files)).not.toContain("Fight for Better Future/bg.png");
  });
});
