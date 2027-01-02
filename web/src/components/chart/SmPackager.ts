/**
 * Client-side StepMania song folder ZIP bundler:
 * - Sanitizes folder and audio filenames (matching `stepcovnet.generator.sm_format`)
 * - Bundles the generator-produced `.sm`, audio, and real Python `pack_art.py`
 *   artwork (`banner.png`, `bg.png`, and optional extracted `jacket.<ext>`) into
 *   a single ready-to-unzip `.zip` via lazily loaded JSZip without re-implementing artwork in TS.
 */

const UNSAFE_PATH_CHARS_RE = /[\\/:*?"<>|;]+/g;

function replaceControlChars(raw: string): string {
  let out = "";
  for (let i = 0; i < raw.length; i++) {
    out += raw.charCodeAt(i) <= 0x1f ? "/" : raw.charAt(i);
  }
  return out;
}

export function sanitizeSongName(raw: string, fallback = "StepCOVNet_Song"): string {
  const cleaned = replaceControlChars(
    raw.normalize("NFKD").replace(/[\u0300-\u036f]/g, ""),
  )
    .replace(UNSAFE_PATH_CHARS_RE, "_")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/^\.+|\.+$/g, "");
  return cleaned.slice(0, 80) || fallback;
}

export function sanitizeAudioFilename(rawFilename: string, songSlug: string): string {
  const extMatch = rawFilename.match(/\.([a-zA-Z0-9]{2,5})$/);
  const ext = extMatch ? extMatch[1].toLowerCase() : "ogg";
  const safeExt = ["mp3", "ogg", "wav", "flac", "m4a"].includes(ext) ? ext : "ogg";
  return `${sanitizeSongName(songSlug, "song")}.${safeExt}`;
}

export function base64ToUint8Array(b64: string): Uint8Array {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

/**
 * Replace or insert `#MUSIC:`, `#JACKET:`, `#BANNER:`, and `#BACKGROUND:` tags
 * inside a StepMania `.sm` string.
 */
type SmHeaderTag = "TITLE" | "MUSIC" | "JACKET" | "BANNER" | "BACKGROUND";

function headerTagPattern(tag: SmHeaderTag): RegExp {
  switch (tag) {
    case "TITLE":
      return /^#TITLE:[^;]*;/im;
    case "MUSIC":
      return /^#MUSIC:[^;]*;/im;
    case "JACKET":
      return /^#JACKET:[^;]*;/im;
    case "BANNER":
      return /^#BANNER:[^;]*;/im;
    case "BACKGROUND":
      return /^#BACKGROUND:[^;]*;/im;
  }
}

export function patchSmHeaders(
  smText: string,
  options: {
    musicFilename: string;
    jacketFilename?: string;
    bannerFilename?: string;
    backgroundFilename?: string;
    title?: string;
    clearMissingArt?: boolean;
  },
): string {
  let result = smText;

  const upsertTag = (tag: SmHeaderTag, rawValue: string) => {
    const value = rawValue.replace(/[;\r\n]/g, " ").trim();
    const re = headerTagPattern(tag);
    if (re.test(result)) {
      result = result.replace(re, () => `#${tag}:${value};`);
    } else if (/^#TITLE:[^;]*;/im.test(result)) {
      result = result.replace(
        /^#TITLE:[^;]*;/im,
        (matched) => `${matched}\n#${tag}:${value};`,
      );
    } else {
      result = `#${tag}:${value};\n${result}`;
    }
  };

  const clearTagIfPresent = (tag: SmHeaderTag) => {
    const re = headerTagPattern(tag);
    if (re.test(result)) {
      result = result.replace(re, () => `#${tag}:;`);
    }
  };

  if (options.title) {
    upsertTag("TITLE", options.title.replace(/[;:\r\n]+/g, " ").replace(/\s+/g, " "));
  }
  upsertTag("MUSIC", options.musicFilename);
  if (options.jacketFilename) {
    upsertTag("JACKET", options.jacketFilename);
  } else if (options.clearMissingArt) {
    clearTagIfPresent("JACKET");
  }
  if (options.bannerFilename) {
    upsertTag("BANNER", options.bannerFilename);
  } else if (options.clearMissingArt) {
    clearTagIfPresent("BANNER");
  }
  if (options.backgroundFilename) {
    upsertTag("BACKGROUND", options.backgroundFilename);
  } else if (options.clearMissingArt) {
    clearTagIfPresent("BACKGROUND");
  }
  return result;
}

export interface PackageZipOptions {
  title: string;
  smText: string;
  audioData: Blob | Uint8Array | ArrayBuffer;
  audioFilename: string;
  jacketData?: Blob | Uint8Array | ArrayBuffer | null;
  jacketFilename?: string;
  bannerData?: Blob | Uint8Array | ArrayBuffer | null;
  backgroundData?: Blob | Uint8Array | ArrayBuffer | null;
}

export interface SmOnlyExportOptions {
  title: string;
  smText: string;
  audioFilename: string;
}

/**
 * Build a standalone patched `.sm` chart file without bundling third-party
 * streamed audio (used for streamed Audius tracks to respect artist rights).
 */
export function buildStepManiaSmFile(options: SmOnlyExportOptions): {
  smBlob: Blob;
  smFilename: string;
  folderName: string;
} {
  const folderName = sanitizeSongName(options.title, "StepCOVNet_Song");
  const safeAudioName = sanitizeAudioFilename(options.audioFilename, folderName);
  const patchedSm = patchSmHeaders(options.smText, {
    title: options.title,
    musicFilename: safeAudioName,
    clearMissingArt: true,
  });
  return {
    smBlob: new Blob([patchedSm], { type: "text/plain;charset=utf-8" }),
    smFilename: `${folderName}.sm`,
    folderName,
  };
}

/**
 * Build a ready-to-unzip StepMania song folder `.zip` containing:
 *   `<SongFolder>/<SongFolder>.sm`
 *   `<SongFolder>/<audioFilename>`
 *   plus any generator-produced artwork (`banner.png`, `bg.png`, `jacket.<ext>`).
 */
export async function buildStepManiaZip(
  options: PackageZipOptions,
): Promise<{ zipBlob: Blob; zipFilename: string; folderName: string }> {
  const folderName = sanitizeSongName(options.title, "StepCOVNet_Song");
  const safeAudioName = sanitizeAudioFilename(options.audioFilename, folderName);

  const jacketFilename = options.jacketData
    ? sanitizeSongName(options.jacketFilename || "jacket.png", "jacket.png")
    : undefined;
  const bannerFilename = options.bannerData ? "banner.png" : undefined;
  const backgroundFilename = options.backgroundData ? "bg.png" : undefined;

  const patchedSm = patchSmHeaders(options.smText, {
    title: options.title,
    musicFilename: safeAudioName,
    jacketFilename,
    bannerFilename,
    backgroundFilename,
    clearMissingArt: true,
  });

  const { default: JSZip } = await import("jszip");
  const zip = new JSZip();
  const folder = zip.folder(folderName);
  if (!folder) {
    throw new Error("Failed to create ZIP folder");
  }
  folder.file(`${folderName}.sm`, patchedSm);
  folder.file(safeAudioName, options.audioData);
  if (options.jacketData && jacketFilename) {
    folder.file(jacketFilename, options.jacketData);
  }
  if (options.bannerData && bannerFilename) {
    folder.file(bannerFilename, options.bannerData);
  }
  if (options.backgroundData && backgroundFilename) {
    folder.file(backgroundFilename, options.backgroundData);
  }

  const zipBlob = await zip.generateAsync({ type: "blob" });
  return {
    zipBlob,
    zipFilename: `${folderName}.zip`,
    folderName,
  };
}
