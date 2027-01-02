import { Capacitor } from "@capacitor/core";
import { FilePicker } from "@capawesome/capacitor-file-picker";
import {
  MAX_AUDIO_BYTES,
  mimeTypeForAudioExt,
  titleFromFilename,
  validateAudioCandidate,
  type AllowedAudioExt,
} from "./audioValidate";
import { UserFacingError } from "./userError";

export interface PickedAudioFile {
  filename: string;
  title: string;
  mimeType: string;
  ext: AllowedAudioExt;
  sizeBytes: number;
  durationSec: number;
  blob: Blob;
}

/**
 * Detect user-initiated file-picker cancellation across Android SAF / iOS document
 * picker (@capawesome/capacitor-file-picker rejects with "pickFiles canceled.")
 * so cancelling a picker silently returns null instead of showing an error alert.
 */
export function isFilePickerCanceledError(err: unknown): boolean {
  if (typeof err === "string") {
    return /\bcancel(?:ed|led|lation)?\b/i.test(err);
  }
  if (!err || typeof err !== "object") return false;
  const record = err as { name?: unknown; message?: unknown; code?: unknown };
  if (record.name === "AbortError") return true;
  if (typeof record.code === "string") {
    const code = record.code.toUpperCase();
    if (
      code === "ABORT_ERR" ||
      code === "ERR_CANCELED" ||
      code === "CANCELED" ||
      code === "CANCELLED"
    ) {
      return true;
    }
  }
  if (
    typeof record.message === "string" &&
    /\bcancel(?:ed|led|lation)?\b/i.test(record.message)
  ) {
    return true;
  }
  return false;
}

/**
 * Return true only for concrete `audio/<subtype>` MIME types (rejecting empty,
 * whitespace, generic `application/octet-stream` / `binary/octet-stream`,
 * non-audio types like `text/plain`, and wildcard `audio/*`).
 */
export function isConcreteAudioMime(raw: string | undefined | null): boolean {
  if (!raw) return false;
  const base = raw.split(";")[0].trim().toLowerCase();
  if (!base.startsWith("audio/") || base === "audio/*") {
    return false;
  }
  const subtype = base.slice("audio/".length);
  return subtype.length > 0 && !/\s/.test(subtype);
}

/**
 * Resolve a normalized lowercase concrete `audio/*` MIME type from a picker's
 * reported MIME string, falling back to the validated file extension.
 */
export function resolveConcreteAudioMime(
  rawMime: string | undefined | null,
  ext: AllowedAudioExt,
): string {
  if (isConcreteAudioMime(rawMime)) {
    return rawMime!.split(";")[0].trim().toLowerCase();
  }
  return mimeTypeForAudioExt(ext);
}

/**
 * Ensure picked audio blobs carry a concrete `audio/*` MIME type so iOS WKWebView
 * and Android WebView can decode `blob:` URLs for duration probing and inline
 * pre-generation audio preview (Android SAF `fetch(webPath).blob()` often
 * returns empty, `application/octet-stream`, `binary/octet-stream`, or non-audio types).
 */
export function ensureTypedAudioBlob(blob: Blob, mimeType: string): Blob {
  if (isConcreteAudioMime(blob.type)) {
    return blob;
  }
  if (!isConcreteAudioMime(mimeType)) {
    return blob;
  }
  const normalized = mimeType.split(";")[0].trim().toLowerCase();
  return new Blob([blob], { type: normalized });
}

export async function probeAudioDurationSec(blob: Blob): Promise<number> {
  if (typeof window === "undefined" || typeof Audio === "undefined") {
    return 0;
  }
  return new Promise((resolve) => {
    const url = URL.createObjectURL(blob);
    const audio = new Audio();
    audio.preload = "metadata";
    audio.setAttribute("playsinline", "true");
    const timer = window.setTimeout(() => {
      cleanup();
      resolve(0);
    }, 5000);
    const cleanup = () => {
      window.clearTimeout(timer);
      audio.onloadedmetadata = null;
      audio.onerror = null;
      try {
        audio.removeAttribute("src");
        audio.load();
      } catch {
        // Ignore media reset errors in non-DOM test environments
      }
      URL.revokeObjectURL(url);
    };
    audio.onloadedmetadata = () => {
      const dur = Number.isFinite(audio.duration) ? audio.duration : 0;
      cleanup();
      resolve(dur);
    };
    audio.onerror = () => {
      cleanup();
      resolve(0);
    };
    audio.src = url;
  });
}

async function readBlobHeader(blob: Blob, length = 32): Promise<Uint8Array> {
  const slice = blob.slice(0, length);
  if (typeof slice.arrayBuffer === "function") {
    return new Uint8Array(await slice.arrayBuffer());
  }
  return new Uint8Array(0);
}

/**
 * Picks an audio file using Android SAF (via @capawesome/capacitor-file-picker,
 * requiring ZERO READ_MEDIA_AUDIO / READ_EXTERNAL_STORAGE permissions), with a
 * clean browser file-picker fallback for `npm run dev`.
 */
export async function pickAndValidateAudio(): Promise<PickedAudioFile | null> {
  let blob: Blob;
  let filename: string;
  let rawMime: string;

  if (Capacitor.isNativePlatform()) {
    let result: Awaited<ReturnType<typeof FilePicker.pickFiles>>;
    try {
      result = await FilePicker.pickFiles({
        types: ["audio/*"],
        limit: 1,
        readData: false,
      });
    } catch (err) {
      if (isFilePickerCanceledError(err)) return null;
      throw err;
    }
    const picked = result.files[0];
    if (!picked) return null;

    filename = picked.name || "song.mp3";
    rawMime = picked.mimeType || "application/octet-stream";

    if (typeof picked.size === "number" && picked.size > MAX_AUDIO_BYTES) {
      throw new UserFacingError("That file is over 25 MB. Please choose a smaller audio file.");
    }

    const fileUrl =
      picked.webPath ??
      (picked.path ? Capacitor.convertFileSrc(picked.path) : undefined);
    if (fileUrl) {
      let resp: Response;
      try {
        resp = await fetch(fileUrl);
      } catch {
        throw new UserFacingError("Could not read that audio file. Please choose another song.");
      }
      if (!resp.ok) {
        throw new UserFacingError("Could not read that audio file. Please choose another song.");
      }
      blob = await resp.blob();
    } else if (picked.blob) {
      blob = picked.blob;
    } else {
      throw new UserFacingError("Could not read that audio file. Please choose another song.");
    }
  } else {
    const file = await pickFileInBrowser(".mp3,.m4a,.wav,.flac,.ogg,audio/*");
    if (!file) return null;
    filename = file.name;
    rawMime = file.type || "application/octet-stream";
    blob = file;
  }

  const headerBytes = await readBlobHeader(blob, 32);
  const initialCheck = validateAudioCandidate({
    filename,
    sizeBytes: blob.size,
    headerBytes,
  });
  if (!initialCheck.ok || !initialCheck.ext) {
    throw new UserFacingError(
      initialCheck.error || "Please choose an MP3, M4A, WAV, FLAC, or OGG song.",
    );
  }

  const initialMimeType = resolveConcreteAudioMime(rawMime, initialCheck.ext);
  const typedBlob = ensureTypedAudioBlob(blob, initialMimeType);

  const durationSec = await probeAudioDurationSec(typedBlob);
  const finalCheck = validateAudioCandidate({
    filename,
    sizeBytes: typedBlob.size,
    headerBytes,
    durationSec: durationSec > 0 ? durationSec : undefined,
  });
  if (!finalCheck.ok || !finalCheck.ext) {
    throw new UserFacingError(
      finalCheck.error || "Could not read this audio file. Please choose another song.",
    );
  }

  const mimeType = resolveConcreteAudioMime(rawMime, finalCheck.ext);
  const finalBlob = ensureTypedAudioBlob(typedBlob, mimeType);

  return {
    filename,
    title: titleFromFilename(filename),
    mimeType,
    ext: finalCheck.ext,
    sizeBytes: finalBlob.size,
    durationSec,
    blob: finalBlob,
  };
}

export const MAX_COVER_BYTES = 5 * 1024 * 1024;
export const ALLOWED_COVER_EXTS = [".png", ".jpg", ".jpeg", ".webp"] as const;

export interface PickedCoverImage {
  bytes: Uint8Array;
  filename: string;
  mimeType: string;
  previewUrl: string;
}

function coverExtFromFilename(filename: string): string | null {
  const match = filename.trim().toLowerCase().match(/(\.[a-z0-9]{2,5})$/);
  if (!match) return null;
  return (ALLOWED_COVER_EXTS as readonly string[]).includes(match[1])
    ? match[1]
    : null;
}

function coverMimeFromExt(ext: string): string {
  switch (ext) {
    case ".jpg":
    case ".jpeg":
      return "image/jpeg";
    case ".webp":
      return "image/webp";
    default:
      return "image/png";
  }
}

export function validateCoverImageCandidate(input: {
  filename: string;
  sizeBytes: number;
}): { ok: true; ext: string; mimeType: string } | { ok: false; error: string } {
  const ext = coverExtFromFilename(input.filename);
  if (!ext) {
    return {
      ok: false,
      error: "Please choose a PNG, JPG, JPEG, or WebP cover image.",
    };
  }
  if (!Number.isFinite(input.sizeBytes) || input.sizeBytes <= 0) {
    return { ok: false, error: "Selected image file is empty." };
  }
  if (input.sizeBytes > MAX_COVER_BYTES) {
    return { ok: false, error: "That image is over 5 MB. Please choose a smaller image." };
  }
  return { ok: true, ext, mimeType: coverMimeFromExt(ext) };
}

function pickFileInBrowser(accept: string): Promise<File | null> {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = accept;
    const supportsCancelEvent = "oncancel" in input;
    let settled = false;
    let focusTimer: ReturnType<typeof setTimeout> | null = null;
    const finish = (file: File | null) => {
      if (settled) return;
      settled = true;
      if (focusTimer !== null) {
        clearTimeout(focusTimer);
        focusTimer = null;
      }
      if (typeof window !== "undefined") {
        window.removeEventListener("focus", onWindowFocus);
      }
      resolve(file);
    };
    const onWindowFocus = () => {
      if (settled) return;
      // Fallback only for older WebViews/Safari lacking input "cancel":
      // allow ample grace time for large/cloud-backed files to fire "change".
      focusTimer = setTimeout(() => {
        focusTimer = null;
        finish(input.files?.[0] ?? null);
      }, 1000);
    };
    input.addEventListener("change", () => finish(input.files?.[0] ?? null), {
      once: true,
    });
    input.addEventListener("cancel", () => finish(null), { once: true });
    if (!supportsCancelEvent && typeof window !== "undefined") {
      window.addEventListener("focus", onWindowFocus, { once: true });
    }
    try {
      input.click();
    } catch {
      finish(null);
    }
  });
}

function createCoverPreviewUrl(bytes: Uint8Array, mimeType: string): string {
  if (typeof URL !== "undefined" && typeof Blob !== "undefined" && URL.createObjectURL) {
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    return URL.createObjectURL(new Blob([copy], { type: mimeType }));
  }
  return "";
}

/**
 * Picks a custom jacket/cover image (<= 5 MB, PNG/JPG/JPEG/WebP) using Android SAF
 * with readData: false (enforcing the 5 MB cap before fetching), or a browser fallback.
 */
export async function pickCoverImage(): Promise<PickedCoverImage | null> {
  let blob: Blob;
  let filename: string;

  if (Capacitor.isNativePlatform()) {
    let result: Awaited<ReturnType<typeof FilePicker.pickFiles>>;
    try {
      result = await FilePicker.pickFiles({
        types: ["image/*"],
        limit: 1,
        readData: false,
      });
    } catch (err) {
      if (isFilePickerCanceledError(err)) return null;
      throw err;
    }
    const picked = result.files[0];
    if (!picked) return null;

    filename = picked.name || "cover.png";

    if (typeof picked.size === "number" && picked.size > MAX_COVER_BYTES) {
      throw new UserFacingError("That image is over 5 MB. Please choose a smaller image.");
    }

    const extCheck = coverExtFromFilename(filename);
    if (!extCheck) {
      throw new UserFacingError("Please choose a PNG, JPG, JPEG, or WebP cover image.");
    }

    const fileUrl =
      picked.webPath ??
      (picked.path ? Capacitor.convertFileSrc(picked.path) : undefined);
    if (fileUrl) {
      let resp: Response;
      try {
        resp = await fetch(fileUrl);
      } catch {
        throw new UserFacingError("Could not read that image. Please choose another image.");
      }
      if (!resp.ok) {
        throw new UserFacingError("Could not read that image. Please choose another image.");
      }
      blob = await resp.blob();
    } else if (picked.blob) {
      blob = picked.blob;
    } else {
      throw new UserFacingError("Could not read that image. Please choose another image.");
    }
  } else {
    const file = await pickFileInBrowser("image/*");
    if (!file) return null;
    filename = file.name;
    blob = file;
  }

  const check = validateCoverImageCandidate({
    filename,
    sizeBytes: blob.size,
  });
  if (!check.ok) {
    throw new UserFacingError(check.error);
  }

  const bytes = new Uint8Array(await blob.arrayBuffer());
  if (bytes.byteLength > MAX_COVER_BYTES) {
    throw new UserFacingError("That image is over 5 MB. Please choose a smaller image.");
  }
  const mimeType = check.mimeType;

  return {
    bytes,
    filename,
    mimeType,
    previewUrl: createCoverPreviewUrl(bytes, mimeType),
  };
}
