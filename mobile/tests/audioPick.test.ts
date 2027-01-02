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
  ensureTypedAudioBlob,
  isConcreteAudioMime,
  isFilePickerCanceledError,
  pickAndValidateAudio,
  pickCoverImage,
  probeAudioDurationSec,
  resolveConcreteAudioMime,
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
    expect(picked?.blob.type).toBe("audio/mpeg");
  });

  it("assigns a real audio MIME type to untyped, octet-stream, binary, whitespace, or non-audio blobs", async () => {
    // Concrete MIME predicate & resolver edge cases
    expect(isConcreteAudioMime("")).toBe(false);
    expect(isConcreteAudioMime("audio/mpeg")).toBe(true);
    expect(isConcreteAudioMime("AUDIO/MP4; codecs=mp4a")).toBe(true);
    expect(isConcreteAudioMime("audio/*")).toBe(false);
    expect(isConcreteAudioMime("application/octet-stream")).toBe(false);
    expect(isConcreteAudioMime("APPLICATION/OCTET-STREAM")).toBe(false);
    expect(isConcreteAudioMime("binary/octet-stream")).toBe(false);
    expect(isConcreteAudioMime("text/plain")).toBe(false);
    expect(isConcreteAudioMime("   ")).toBe(false);
    expect(resolveConcreteAudioMime("", "wav")).toBe("audio/wav");
    expect(resolveConcreteAudioMime("text/plain", "mp3")).toBe("audio/mpeg");
    expect(resolveConcreteAudioMime("binary/octet-stream", "mp3")).toBe("audio/mpeg");
    expect(resolveConcreteAudioMime("APPLICATION/OCTET-STREAM", "m4a")).toBe("audio/mp4");
    expect(resolveConcreteAudioMime("AUDIO/MP4; codecs=mp4a", "m4a")).toBe("audio/mp4");
    expect(resolveConcreteAudioMime("   ", "ogg")).toBe("audio/ogg");
    expect(resolveConcreteAudioMime("audio/*", "flac")).toBe("audio/flac");
    expect(resolveConcreteAudioMime("AUDIO/MPEG", "mp3")).toBe("audio/mpeg");

    // ensureTypedAudioBlob upgrades empty, generic, uppercase, binary, and non-audio blob types
    const untyped = new Blob([MP3_ID3_HEADER]);
    const typedFromEmpty = ensureTypedAudioBlob(untyped, "audio/mpeg");
    expect(typedFromEmpty.type).toBe("audio/mpeg");
    expect(typedFromEmpty.size).toBe(MP3_ID3_HEADER.byteLength);

    const generic = new Blob([MP3_ID3_HEADER], { type: "application/octet-stream" });
    expect(ensureTypedAudioBlob(generic, "AUDIO/MP4").type).toBe("audio/mp4");

    const nonAudio = new Blob([MP3_ID3_HEADER], { type: "text/plain" });
    expect(ensureTypedAudioBlob(nonAudio, "audio/mpeg").type).toBe("audio/mpeg");

    // Never wraps into an invalid target MIME like binary/octet-stream or uppercase octet-stream
    expect(ensureTypedAudioBlob(untyped, "binary/octet-stream")).toBe(untyped);
    expect(ensureTypedAudioBlob(untyped, "APPLICATION/OCTET-STREAM")).toBe(untyped);
    expect(ensureTypedAudioBlob(untyped, "audio/*")).toBe(untyped);

    const alreadyTyped = new Blob([MP3_ID3_HEADER], { type: "audio/flac" });
    expect(ensureTypedAudioBlob(alreadyTyped, "audio/mpeg")).toBe(alreadyTyped);

    // End-to-end SAF fetch returning binary/octet-stream & whitespace rawMime falls back to ext MIME
    const fetchSpy = vi.fn(
      async () =>
        new Response(MP3_ID3_HEADER, {
          status: 200,
          headers: { "Content-Type": "application/octet-stream" },
        }),
    );
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    for (const rawMime of ["binary/octet-stream", "APPLICATION/OCTET-STREAM", "   ", "text/plain"]) {
      mockPickFiles.mockResolvedValueOnce({
        files: [
          {
            name: "SAF_Track.mp3",
            mimeType: rawMime,
            size: MP3_ID3_HEADER.byteLength,
            webPath: "https://localhost/webpath/SAF_Track.mp3",
          },
        ],
      });

      const picked = await pickAndValidateAudio();
      expect(picked?.mimeType).toBe("audio/mpeg");
      expect(picked?.blob.type).toBe("audio/mpeg");
    }
  });

  it("probes audio duration with playsinline metadata and cleans up src/load/objectURL", async () => {
    const origWindow = globalThis.window;
    const origAudio = globalThis.Audio;
    const origCreateObjectURL = URL.createObjectURL;
    const origRevokeObjectURL = URL.revokeObjectURL;

    const ops: string[] = [];
    class FakeAudio {
      preload = "";
      duration = 142.5;
      onloadedmetadata: (() => void) | null = null;
      onerror: (() => void) | null = null;
      setAttribute(name: string, val: string) {
        ops.push(`attr:${name}=${val}`);
      }
      removeAttribute(name: string) {
        ops.push(`remove:${name}`);
      }
      load() {
        ops.push("load");
      }
      set src(val: string) {
        ops.push(`src:${val}`);
        queueMicrotask(() => this.onloadedmetadata?.());
      }
    }

    try {
      Object.defineProperty(globalThis, "window", {
        value: { setTimeout: globalThis.setTimeout, clearTimeout: globalThis.clearTimeout },
        configurable: true,
      });
      Object.defineProperty(globalThis, "Audio", { value: FakeAudio, configurable: true });
      URL.createObjectURL = vi.fn(() => "blob:probe-1");
      URL.revokeObjectURL = vi.fn((u: string) => ops.push(`revoke:${u}`));

      const dur = await probeAudioDurationSec(new Blob([MP3_ID3_HEADER], { type: "audio/mpeg" }));
      expect(dur).toBe(142.5);
      expect(ops).toEqual([
        "attr:playsinline=true",
        "src:blob:probe-1",
        "remove:src",
        "load",
        "revoke:blob:probe-1",
      ]);

      // Error and non-finite (Infinity) duration both resolve 0 and clean up cleanly
      ops.length = 0;
      class ErrorAudio extends FakeAudio {
        override set src(val: string) {
          ops.push(`src:${val}`);
          queueMicrotask(() => this.onerror?.());
        }
      }
      Object.defineProperty(globalThis, "Audio", { value: ErrorAudio, configurable: true });
      expect(await probeAudioDurationSec(new Blob([MP3_ID3_HEADER], { type: "audio/mpeg" }))).toBe(0);
      expect(ops).toContain("remove:src");
      expect(ops).toContain("load");
      expect(ops).toContain("revoke:blob:probe-1");

      ops.length = 0;
      class InfiniteDurationAudio extends FakeAudio {
        override duration = Number.POSITIVE_INFINITY;
      }
      Object.defineProperty(globalThis, "Audio", {
        value: InfiniteDurationAudio,
        configurable: true,
      });
      expect(await probeAudioDurationSec(new Blob([MP3_ID3_HEADER], { type: "audio/mpeg" }))).toBe(0);
      expect(ops).toContain("remove:src");
      expect(ops).toContain("load");
      expect(ops).toContain("revoke:blob:probe-1");
    } finally {
      Object.defineProperty(globalThis, "window", { value: origWindow, configurable: true });
      Object.defineProperty(globalThis, "Audio", { value: origAudio, configurable: true });
      URL.createObjectURL = origCreateObjectURL;
      URL.revokeObjectURL = origRevokeObjectURL;
    }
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

    // Wildcard or parameterized SVG rawMime must normalize to the validated extension MIME
    mockPickFiles.mockResolvedValue({
      files: [
        {
          name: "cover.png",
          mimeType: "image/svg+xml; charset=utf-8",
          size: pngBytes.byteLength,
          webPath: "https://localhost/webpath/cover.png",
        },
      ],
    });
    const sanitized = await pickCoverImage();
    expect(sanitized?.mimeType).toBe("image/png");
  });

  it("settles browser file picker cleanly across cancel, focus fallback, change within grace, and native oncancel support", async () => {
    vi.useFakeTimers();
    mockIsNativePlatform.mockReturnValue(false);
    const origDocument = globalThis.document;
    const origWindow = globalThis.window;

    const makeBrowserHarness = (opts: { supportsOnCancel: boolean }) => {
      const inputListeners = new Map<string, () => void>();
      const windowListeners = new Map<string, () => void>();
      const fakeInput: Record<string, unknown> = {
        type: "",
        accept: "",
        files: [] as File[],
        addEventListener: (ev: string, fn: () => void) => {
          inputListeners.set(ev, fn);
        },
        click: vi.fn(),
      };
      if (opts.supportsOnCancel) {
        fakeInput.oncancel = null;
      }
      const addWindowListener = vi.fn((ev: string, fn: () => void) => {
        windowListeners.set(ev, fn);
      });
      const removeWindowListener = vi.fn((ev: string) => {
        windowListeners.delete(ev);
      });
      Object.defineProperty(globalThis, "document", {
        value: { createElement: () => fakeInput },
        configurable: true,
      });
      Object.defineProperty(globalThis, "window", {
        value: {
          addEventListener: addWindowListener,
          removeEventListener: removeWindowListener,
        },
        configurable: true,
      });
      return { fakeInput, inputListeners, windowListeners, addWindowListener, removeWindowListener };
    };

    try {
      // 1. Modern browser with native `oncancel`: does NOT attach window focus fallback
      const modern = makeBrowserHarness({ supportsOnCancel: true });
      modern.fakeInput.click = () => modern.inputListeners.get("cancel")?.();
      await expect(pickCoverImage()).resolves.toBeNull();
      expect(modern.addWindowListener).not.toHaveBeenCalled();

      // 2. Older browser lacking `oncancel`: window focus settles null after grace window
      const legacy = makeBrowserHarness({ supportsOnCancel: false });
      legacy.fakeInput.click = () => legacy.windowListeners.get("focus")?.();
      const pendingDismiss = pickCoverImage();
      await vi.advanceTimersByTimeAsync(1050);
      await expect(pendingDismiss).resolves.toBeNull();
      expect(legacy.addWindowListener).toHaveBeenCalledWith("focus", expect.any(Function), { once: true });
      expect(legacy.removeWindowListener).toHaveBeenCalledWith("focus", expect.any(Function));

      // 3. Legacy browser where `change` arrives within grace window cancels timer and returns File
      const slowFile = new File([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], "art.png", {
        type: "image/*",
      });
      const grace = makeBrowserHarness({ supportsOnCancel: false });
      grace.fakeInput.click = () => {
        grace.windowListeners.get("focus")?.();
        setTimeout(() => {
          grace.fakeInput.files = [slowFile];
          grace.inputListeners.get("change")?.();
        }, 500);
      };
      const pendingPick = pickCoverImage();
      await vi.advanceTimersByTimeAsync(600);
      const picked = await pendingPick;
      expect(picked?.filename).toBe("art.png");
      expect(picked?.mimeType).toBe("image/png");
      expect(vi.getTimerCount()).toBe(0);
    } finally {
      vi.useRealTimers();
      Object.defineProperty(globalThis, "document", { value: origDocument, configurable: true });
      Object.defineProperty(globalThis, "window", { value: origWindow, configurable: true });
    }
  });
});
