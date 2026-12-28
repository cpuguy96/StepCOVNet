import { beforeEach, describe, expect, it, vi } from "vitest";

const mockShare = vi.fn();
const mockWriteFile = vi.fn(async () => ({ uri: "file:///cache/test.zip" }));
const mockLoadUserSongExportBlobs = vi.fn(async () => ({
  audioBytes: new Uint8Array([1, 2, 3, 4]),
  bannerBytes: null,
  backgroundBytes: null,
  jacketBytes: null,
}));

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
  uint8ArrayToBase64: () => "AQIDBA==",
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

describe("exportSm", () => {
  beforeEach(() => {
    vi.clearAllMocks();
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

  it("returns zip filename on successful native share", async () => {
    mockShare.mockResolvedValueOnce({ activityType: "test" });
    const result = await exportSongAsSmZip(SONG);
    expect(result).toMatch(/\.zip$/);
  });
});
