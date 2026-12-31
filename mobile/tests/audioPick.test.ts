import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MAX_AUDIO_BYTES } from "../src/services/audioValidate";

const mockPickFiles = vi.fn();
const mockIsNativePlatform = vi.fn(() => true);
const mockConvertFileSrc = vi.fn((p: string) => `https://localhost/_capacitor_file_${p}`);

vi.mock("@capacitor/core", () => ({
  Capacitor: {
    isNativePlatform: () => mockIsNativePlatform(),
    convertFileSrc: (p: string) => mockConvertFileSrc(p),
  },
}));

vi.mock("@capawesome/capacitor-file-picker", () => ({
  FilePicker: {
    pickFiles: (...args: unknown[]) => mockPickFiles(...args),
  },
}));

import {
  MAX_COVER_BYTES,
  isFilePickerCanceledError,
  pickAndValidateAudio,
  pickCoverImage,
} from "../src/services/audioPick";

const MP3_ID3_HEADER = new Uint8Array([0x49, 0x44, 0x33, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);

describe("audioPick", () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
    mockIsNativePlatform.mockReturnValue(true);
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it("requests readData: false and rejects >25 MB files before calling fetch", async () => {
    const fetchSpy = vi.fn();
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    mockPickFiles.mockResolvedValue({
      files: [
        {
          name: "huge.mp3",
          mimeType: "audio/mpeg",
          size: MAX_AUDIO_BYTES + 1,
          path: "/storage/huge.mp3",
          webPath: "https://localhost/_capacitor_file_/storage/huge.mp3",
        },
      ],
    });

    await expect(pickAndValidateAudio()).rejects.toThrow("25 MB");
    expect(mockPickFiles).toHaveBeenCalledWith({
      types: ["audio/*"],
      limit: 1,
      readData: false,
    });
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("fetches via webPath when size is within limit and validates magic bytes", async () => {
    const fetchSpy = vi.fn(async () => new Response(MP3_ID3_HEADER, { status: 200 }));
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    mockPickFiles.mockResolvedValue({
      files: [
        {
          name: "My_Track.mp3",
          mimeType: "audio/mpeg",
          size: MP3_ID3_HEADER.byteLength,
          path: "/storage/My_Track.mp3",
          webPath: "https://localhost/webpath/My_Track.mp3",
        },
      ],
    });

    const picked = await pickAndValidateAudio();
    expect(mockPickFiles).toHaveBeenCalledWith({
      types: ["audio/*"],
      limit: 1,
      readData: false,
    });
    expect(fetchSpy).toHaveBeenCalledWith("https://localhost/webpath/My_Track.mp3");
    expect(picked?.filename).toBe("My_Track.mp3");
    expect(picked?.title).toBe("My Track");
    expect(picked?.ext).toBe("mp3");
    expect(picked?.sizeBytes).toBe(MP3_ID3_HEADER.byteLength);
  });

  it("falls back to Capacitor.convertFileSrc(path) when webPath is absent", async () => {
    const fetchSpy = vi.fn(async () => new Response(MP3_ID3_HEADER, { status: 200 }));
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    mockPickFiles.mockResolvedValue({
      files: [
        {
          name: "fallback.mp3",
          mimeType: "audio/mpeg",
          size: MP3_ID3_HEADER.byteLength,
          path: "/cache/fallback.mp3",
        },
      ],
    });

    const picked = await pickAndValidateAudio();
    expect(mockConvertFileSrc).toHaveBeenCalledWith("/cache/fallback.mp3");
    expect(fetchSpy).toHaveBeenCalledWith("https://localhost/_capacitor_file_/cache/fallback.mp3");
    expect(picked?.ext).toBe("mp3");
  });

  it("falls back to picked.blob when neither webPath nor path is provided", async () => {
    const fetchSpy = vi.fn();
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    mockPickFiles.mockResolvedValue({
      files: [
        {
          name: "web_song.mp3",
          mimeType: "audio/mpeg",
          size: MP3_ID3_HEADER.byteLength,
          blob: new Blob([MP3_ID3_HEADER], { type: "audio/mpeg" }),
        },
      ],
    });

    const picked = await pickAndValidateAudio();
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(picked?.title).toBe("web song");
    expect(picked?.ext).toBe("mp3");
  });

  it("returns null when the user cancels picking (empty result or native cancel error)", async () => {
    mockPickFiles.mockResolvedValue({ files: [] });
    expect(await pickAndValidateAudio()).toBeNull();

    // Android SAF @capawesome/capacitor-file-picker rejects with "pickFiles canceled."
    mockPickFiles.mockRejectedValue(new Error("pickFiles canceled."));
    expect(await pickAndValidateAudio()).toBeNull();
    expect(await pickCoverImage()).toBeNull();

    mockPickFiles.mockRejectedValue({ code: "ERR_CANCELED", message: "User cancelled" });
    expect(await pickAndValidateAudio()).toBeNull();
    expect(await pickCoverImage()).toBeNull();

    // Real I/O errors still propagate cleanly
    expect(isFilePickerCanceledError(new Error("pickFiles canceled."))).toBe(true);
    expect(isFilePickerCanceledError("Operation cancelled")).toBe(true);
    const abortErr = new Error("Aborted");
    abortErr.name = "AbortError";
    expect(isFilePickerCanceledError(abortErr)).toBe(true);
    expect(isFilePickerCanceledError(new Error("Permission denied"))).toBe(false);
    expect(isFilePickerCanceledError(null)).toBe(false);

    mockPickFiles.mockRejectedValue(new Error("Could not open picker"));
    await expect(pickAndValidateAudio()).rejects.toThrow("Could not open picker");
    await expect(pickCoverImage()).rejects.toThrow("Could not open picker");
  });

  it("pickCoverImage enforces <= 5 MB before fetch and rejects unsupported extensions", async () => {
    const fetchSpy = vi.fn();
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    mockPickFiles.mockResolvedValue({
      files: [
        {
          name: "huge.png",
          mimeType: "image/png",
          size: MAX_COVER_BYTES + 1,
          webPath: "https://localhost/webpath/huge.png",
        },
      ],
    });
    await expect(pickCoverImage()).rejects.toThrow("5 MB");
    expect(mockPickFiles).toHaveBeenCalledWith({
      types: ["image/*"],
      limit: 1,
      readData: false,
    });
    expect(fetchSpy).not.toHaveBeenCalled();

    mockPickFiles.mockResolvedValue({
      files: [
        {
          name: "vector.svg",
          mimeType: "image/svg+xml",
          size: 512,
          webPath: "https://localhost/webpath/vector.svg",
        },
      ],
    });
    await expect(pickCoverImage()).rejects.toThrow("PNG, JPG, JPEG, or WebP");
    expect(fetchSpy).not.toHaveBeenCalled();

    const pngBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47]);
    const validFetch = vi.fn(async () => new Response(pngBytes, { status: 200 }));
    globalThis.fetch = validFetch as unknown as typeof fetch;
    mockPickFiles.mockResolvedValue({
      files: [
        {
          name: "cover.webp",
          mimeType: "image/webp",
          size: pngBytes.byteLength,
          webPath: "https://localhost/webpath/cover.webp",
        },
      ],
    });
    const picked = await pickCoverImage();
    expect(validFetch).toHaveBeenCalledWith("https://localhost/webpath/cover.webp");
    expect(picked?.filename).toBe("cover.webp");
    expect(picked?.mimeType).toBe("image/webp");
    expect(picked?.bytes).toEqual(pngBytes);
  });
});
