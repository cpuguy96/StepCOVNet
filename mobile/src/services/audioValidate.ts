export const MAX_AUDIO_BYTES = 25 * 1024 * 1024;
export const MAX_AUDIO_DURATION_SEC = 360;
export const ALLOWED_AUDIO_EXTENSIONS = ["mp3", "m4a", "wav", "flac", "ogg"] as const;
export type AllowedAudioExt = (typeof ALLOWED_AUDIO_EXTENSIONS)[number];

export interface AudioValidationResult {
  ok: boolean;
  error?: string;
  ext?: AllowedAudioExt;
  detectedFormat?: AllowedAudioExt;
}

export function extractAudioExtension(filename: string): AllowedAudioExt | null {
  const match = filename.trim().match(/\.([a-zA-Z0-9]{2,5})$/);
  if (!match) return null;
  const ext = match[1].toLowerCase();
  if ((ALLOWED_AUDIO_EXTENSIONS as readonly string[]).includes(ext)) {
    return ext as AllowedAudioExt;
  }
  return null;
}

export function mimeTypeForAudioExt(ext: string): string {
  switch (ext.toLowerCase()) {
    case "mp3":
      return "audio/mpeg";
    case "m4a":
      return "audio/mp4";
    case "wav":
      return "audio/wav";
    case "flac":
      return "audio/flac";
    case "ogg":
      return "audio/ogg";
    default:
      return "application/octet-stream";
  }
}

/**
 * Inspect leading file magic bytes to reject spoofed non-audio uploads.
 */
export function detectAudioFormatByMagicBytes(bytes: Uint8Array): AllowedAudioExt | null {
  if (bytes.length < 4) return null;

  // MP3: ID3 tag ("ID3") or MPEG frame sync (0xFF 0xE0+)
  if (bytes[0] === 0x49 && bytes[1] === 0x44 && bytes[2] === 0x33) {
    return "mp3";
  }
  if (bytes[0] === 0xff && (bytes[1] & 0xe0) === 0xe0) {
    return "mp3";
  }

  // WAV: "RIFF"...."WAVE"
  if (
    bytes.length >= 12 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x41 &&
    bytes[10] === 0x56 &&
    bytes[11] === 0x45
  ) {
    return "wav";
  }

  // FLAC: "fLaC"
  if (bytes[0] === 0x66 && bytes[1] === 0x4c && bytes[2] === 0x61 && bytes[3] === 0x43) {
    return "flac";
  }

  // OGG: "OggS"
  if (bytes[0] === 0x4f && bytes[1] === 0x67 && bytes[2] === 0x67 && bytes[3] === 0x53) {
    return "ogg";
  }

  // M4A / MP4 container: "ftyp" at byte offset 4
  if (
    bytes.length >= 8 &&
    bytes[4] === 0x66 &&
    bytes[5] === 0x74 &&
    bytes[6] === 0x79 &&
    bytes[7] === 0x70
  ) {
    return "m4a";
  }

  return null;
}

export function validateAudioCandidate(input: {
  filename: string;
  sizeBytes: number;
  headerBytes?: Uint8Array;
  durationSec?: number;
}): AudioValidationResult {
  const ext = extractAudioExtension(input.filename);
  if (!ext) {
    return {
      ok: false,
      error: "Choose an MP3, M4A, WAV, FLAC, or OGG song.",
    };
  }

  if (!Number.isFinite(input.sizeBytes) || input.sizeBytes <= 0) {
    return { ok: false, error: "This file is empty. Choose another song." };
  }

  if (input.sizeBytes > MAX_AUDIO_BYTES) {
    return { ok: false, error: "This song is over 25 MB. Choose a smaller file." };
  }

  let detectedFormat: AllowedAudioExt | undefined;
  if (input.headerBytes && input.headerBytes.length > 0) {
    const detected = detectAudioFormatByMagicBytes(input.headerBytes);
    if (!detected) {
      return {
        ok: false,
        error: "We couldn't read this audio file. Choose an MP3, M4A, WAV, FLAC, or OGG song.",
      };
    }
    detectedFormat = detected;
  }

  if (
    input.durationSec !== undefined &&
    Number.isFinite(input.durationSec) &&
    input.durationSec > MAX_AUDIO_DURATION_SEC
  ) {
    return {
      ok: false,
      error: "Choose a song that's 6 minutes or shorter.",
    };
  }

  return { ok: true, ext, detectedFormat };
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function titleFromFilename(filename: string): string {
  const normalized = filename.replace(/\\/g, "/");
  const leaf = normalized.split("/").filter(Boolean).pop() ?? "";
  const base = leaf
    .replace(/\.[^.]+$/, "")
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return base.slice(0, 80) || "Untitled Song";
}
