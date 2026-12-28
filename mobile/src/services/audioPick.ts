import { Capacitor } from "@capacitor/core";
import { FilePicker } from "@capawesome/capacitor-file-picker";
import { base64ToUint8Array } from "@chart/SmPackager";
import {
  mimeTypeForAudioExt,
  titleFromFilename,
  validateAudioCandidate,
  type AllowedAudioExt,
} from "./audioValidate";

export interface PickedAudioFile {
  filename: string;
  title: string;
  mimeType: string;
  ext: AllowedAudioExt;
  sizeBytes: number;
  durationSec: number;
  blob: Blob;
}

export async function probeAudioDurationSec(blob: Blob): Promise<number> {
  if (typeof window === "undefined" || typeof Audio === "undefined") {
    return 0;
  }
  return new Promise((resolve) => {
    const url = URL.createObjectURL(blob);
    const audio = new Audio();
    const timer = window.setTimeout(() => {
      cleanup();
      resolve(0);
    }, 5000);
    const cleanup = () => {
      window.clearTimeout(timer);
      audio.onloadedmetadata = null;
      audio.onerror = null;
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
    const result = await FilePicker.pickFiles({
      types: ["audio/*"],
      limit: 1,
      readData: true,
    });
    const picked = result.files[0];
    if (!picked) return null;

    filename = picked.name || "song.mp3";
    rawMime = picked.mimeType || "application/octet-stream";

    if (picked.blob) {
      blob = picked.blob;
    } else if (picked.data) {
      const bytes = base64ToUint8Array(picked.data);
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      blob = new Blob([copy], { type: rawMime });
    } else if (picked.path) {
      const resp = await fetch(Capacitor.convertFileSrc(picked.path));
      if (!resp.ok) {
        throw new Error("Could not read the selected audio file.");
      }
      blob = await resp.blob();
    } else {
      throw new Error("Selected audio file could not be read.");
    }
  } else {
    const file = await pickFileInBrowser();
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
    throw new Error(initialCheck.error || "Unsupported audio file.");
  }

  const durationSec = await probeAudioDurationSec(blob);
  const finalCheck = validateAudioCandidate({
    filename,
    sizeBytes: blob.size,
    headerBytes,
    durationSec: durationSec > 0 ? durationSec : undefined,
  });
  if (!finalCheck.ok || !finalCheck.ext) {
    throw new Error(finalCheck.error || "Audio file validation failed.");
  }

  const mimeType =
    rawMime && rawMime !== "application/octet-stream"
      ? rawMime
      : mimeTypeForAudioExt(finalCheck.ext);

  return {
    filename,
    title: titleFromFilename(filename),
    mimeType,
    ext: finalCheck.ext,
    sizeBytes: blob.size,
    durationSec,
    blob,
  };
}

function pickFileInBrowser(): Promise<File | null> {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = ".mp3,.m4a,.wav,.flac,.ogg,audio/*";
    let settled = false;
    const finish = (file: File | null) => {
      if (settled) return;
      settled = true;
      resolve(file);
    };
    input.addEventListener("change", () => finish(input.files?.[0] ?? null), {
      once: true,
    });
    input.addEventListener("cancel", () => finish(null), { once: true });
    input.click();
  });
}
