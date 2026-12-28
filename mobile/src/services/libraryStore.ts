import { Capacitor } from "@capacitor/core";
import { Directory, Filesystem } from "@capacitor/filesystem";
import { base64ToUint8Array, sanitizeSongName } from "@chart/SmPackager";
import { parseSm, primaryBpm, type DifficultyName } from "@chart/SmParser";
import type { LetterGrade } from "@chart/GameEngine";
import type {
  DifficultyBadge,
  LibrarySong,
  PersonalBest,
  StarterTrackCredit,
  UserSongMeta,
} from "../types/song";
import {
  createDefaultPreferencesAdapter,
  type PreferencesAdapter,
} from "./settingsStore";
import { parseSmTag, sanitizeSmTagValue, updateSmMetadata } from "./smEdit";

const SONGS_INDEX_KEY = "sc_mobile_songs_v1";
const PERSONAL_BESTS_KEY = "sc_mobile_best_scores_v1";
const SONGS_DIR = "songs";

export interface SongFileStorageAdapter {
  writeBinary(relPath: string, bytes: Uint8Array, mimeType?: string): Promise<string>;
  readBinary(relPath: string): Promise<Uint8Array | null>;
  writeText(relPath: string, text: string): Promise<string>;
  readText(relPath: string): Promise<string | null>;
  getPlayableUrl(relPath: string, mimeType?: string): Promise<string>;
  moveFile(fromRelPath: string, toRelPath: string): Promise<string>;
  fileExists(relPath: string): Promise<boolean>;
  deleteDir(relDir: string): Promise<void>;
  deleteFile(relPath: string): Promise<void>;
  clearCache(): Promise<void>;
}

const ALLOWED_JACKET_EXTS = new Set([".png", ".jpg", ".jpeg", ".webp"]);

export function resolveJacketExt(jacketFilename?: string): string {
  if (!jacketFilename) return ".png";
  const trimmed = jacketFilename.trim().toLowerCase();
  const match = trimmed.match(/(\.[a-z0-9]{2,5})$/);
  if (match && ALLOWED_JACKET_EXTS.has(match[1])) {
    return match[1];
  }
  return ".png";
}

export function mimeTypeForImageExt(ext: string): string {
  switch (ext.toLowerCase()) {
    case ".jpg":
    case ".jpeg":
      return "image/jpeg";
    case ".webp":
      return "image/webp";
    default:
      return "image/png";
  }
}

/**
 * Chunked Uint8Array -> base64 conversion avoids call-stack overflow on large MP3/FLAC files.
 */
export function uint8ArrayToBase64(bytes: Uint8Array): string {
  const chunkSize = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const sub = bytes.subarray(i, Math.min(bytes.length, i + chunkSize));
    binary += String.fromCharCode.apply(null, Array.from(sub));
  }
  return btoa(binary);
}

const memoryFiles = new Map<string, Uint8Array>();
const memoryObjectUrls = new Map<string, string>();

const IDB_NAME = "stepcovnet_mobile_files_v1";
const IDB_STORE = "files";

function openWebDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === "undefined") return Promise.resolve(null);
  return new Promise((resolve) => {
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => resolve(null);
  });
}

async function idbPut(key: string, bytes: Uint8Array): Promise<boolean> {
  const db = await openWebDb();
  if (!db) return false;
  return new Promise((resolve) => {
    const tx = db.transaction(IDB_STORE, "readwrite");
    tx.objectStore(IDB_STORE).put(bytes, key);
    tx.oncomplete = () => resolve(true);
    tx.onerror = () => resolve(false);
  });
}

async function idbGet(key: string): Promise<Uint8Array | null> {
  const db = await openWebDb();
  if (!db) return null;
  return new Promise((resolve) => {
    const tx = db.transaction(IDB_STORE, "readonly");
    const req = tx.objectStore(IDB_STORE).get(key);
    req.onsuccess = () => {
      const val = req.result;
      if (val instanceof Uint8Array) resolve(val);
      else if (val instanceof ArrayBuffer) resolve(new Uint8Array(val));
      else resolve(null);
    };
    req.onerror = () => resolve(null);
  });
}

async function idbDeletePrefix(prefix: string): Promise<void> {
  const db = await openWebDb();
  if (!db) return;
  return new Promise((resolve) => {
    const tx = db.transaction(IDB_STORE, "readwrite");
    const store = tx.objectStore(IDB_STORE);
    const req = store.openCursor();
    req.onsuccess = () => {
      const cursor = req.result;
      if (!cursor) return;
      if (String(cursor.key).startsWith(prefix)) {
        cursor.delete();
      }
      cursor.continue();
    };
    tx.oncomplete = () => resolve();
    tx.onerror = () => resolve();
  });
}

export function createDefaultFileStorageAdapter(): SongFileStorageAdapter {
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();

  const revokeUrl = (relPath: string) => {
    const existing = memoryObjectUrls.get(relPath);
    if (existing && typeof URL !== "undefined" && URL.revokeObjectURL) {
      URL.revokeObjectURL(existing);
    }
    memoryObjectUrls.delete(relPath);
  };

  return {
    async writeBinary(relPath, bytes) {
      if (Capacitor.isNativePlatform()) {
        const res = await Filesystem.writeFile({
          path: relPath,
          data: uint8ArrayToBase64(bytes),
          directory: Directory.Data,
          recursive: true,
        });
        return res.uri;
      }
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      memoryFiles.set(relPath, copy);
      revokeUrl(relPath);
      await idbPut(relPath, copy);
      return `idb://${relPath}`;
    },

    async readBinary(relPath) {
      if (Capacitor.isNativePlatform()) {
        try {
          const res = await Filesystem.readFile({
            path: relPath,
            directory: Directory.Data,
          });
          if (typeof res.data === "string") {
            return base64ToUint8Array(res.data);
          }
          if (res.data instanceof Blob) {
            return new Uint8Array(await res.data.arrayBuffer());
          }
          return null;
        } catch {
          return null;
        }
      }
      const mem = memoryFiles.get(relPath);
      if (mem) return mem;
      const fromDb = await idbGet(relPath);
      if (fromDb) {
        memoryFiles.set(relPath, fromDb);
        return fromDb;
      }
      return null;
    },

    async writeText(relPath, text) {
      if (Capacitor.isNativePlatform()) {
        const res = await Filesystem.writeFile({
          path: relPath,
          data: text,
          directory: Directory.Data,
          recursive: true,
          encoding: "utf8" as never,
        });
        return res.uri;
      }
      const bytes = encoder.encode(text);
      memoryFiles.set(relPath, bytes);
      await idbPut(relPath, bytes);
      return `idb://${relPath}`;
    },

    async readText(relPath) {
      if (Capacitor.isNativePlatform()) {
        try {
          const res = await Filesystem.readFile({
            path: relPath,
            directory: Directory.Data,
            encoding: "utf8" as never,
          });
          return typeof res.data === "string" ? res.data : null;
        } catch {
          return null;
        }
      }
      const bytes = await this.readBinary(relPath);
      return bytes ? decoder.decode(bytes) : null;
    },

    async getPlayableUrl(relPath, mimeType = "application/octet-stream") {
      if (Capacitor.isNativePlatform()) {
        const { uri } = await Filesystem.getUri({
          path: relPath,
          directory: Directory.Data,
        });
        return Capacitor.convertFileSrc(uri);
      }
      const cached = memoryObjectUrls.get(relPath);
      if (cached) return cached;
      const bytes = await this.readBinary(relPath);
      if (!bytes) return "";
      if (typeof URL !== "undefined" && typeof Blob !== "undefined" && URL.createObjectURL) {
        const copy = new Uint8Array(bytes.byteLength);
        copy.set(bytes);
        const url = URL.createObjectURL(new Blob([copy], { type: mimeType }));
        memoryObjectUrls.set(relPath, url);
        return url;
      }
      return `data:${mimeType};base64,${uint8ArrayToBase64(bytes)}`;
    },

    async moveFile(fromRelPath, toRelPath) {
      if (Capacitor.isNativePlatform()) {
        const slashIdx = toRelPath.lastIndexOf("/");
        if (slashIdx > 0) {
          const parentDir = toRelPath.slice(0, slashIdx);
          try {
            await Filesystem.mkdir({
              path: parentDir,
              directory: Directory.Data,
              recursive: true,
            });
          } catch {
            // Directory may already exist
          }
        }
        await Filesystem.rename({
          from: fromRelPath,
          to: toRelPath,
          directory: Directory.Data,
          toDirectory: Directory.Data,
        });
        const { uri } = await Filesystem.getUri({
          path: toRelPath,
          directory: Directory.Data,
        });
        return uri;
      }
      const bytes = await this.readBinary(fromRelPath);
      if (!bytes) {
        throw new Error(`Source file not found: ${fromRelPath}`);
      }
      const uri = await this.writeBinary(toRelPath, bytes);
      await this.deleteFile(fromRelPath);
      return uri;
    },

    async fileExists(relPath) {
      if (Capacitor.isNativePlatform()) {
        try {
          await Filesystem.stat({
            path: relPath,
            directory: Directory.Data,
          });
          return true;
        } catch {
          return false;
        }
      }
      if (memoryFiles.has(relPath)) return true;
      const fromDb = await idbGet(relPath);
      if (fromDb) {
        memoryFiles.set(relPath, fromDb);
        return true;
      }
      return false;
    },

    async deleteDir(relDir) {
      if (Capacitor.isNativePlatform()) {
        try {
          await Filesystem.rmdir({
            path: relDir,
            directory: Directory.Data,
            recursive: true,
          });
        } catch {
          // Ignore if directory does not exist
        }
        return;
      }
      const prefix = relDir.endsWith("/") ? relDir : `${relDir}/`;
      for (const key of Array.from(memoryFiles.keys())) {
        if (key.startsWith(prefix)) {
          memoryFiles.delete(key);
          revokeUrl(key);
        }
      }
      await idbDeletePrefix(prefix);
    },

    async deleteFile(relPath) {
      if (Capacitor.isNativePlatform()) {
        try {
          await Filesystem.deleteFile({
            path: relPath,
            directory: Directory.Data,
          });
        } catch {
          // Ignore if missing
        }
        return;
      }
      memoryFiles.delete(relPath);
      revokeUrl(relPath);
      await idbDeletePrefix(relPath);
    },

    async clearCache() {
      if (Capacitor.isNativePlatform()) {
        try {
          const listing = await Filesystem.readdir({
            path: "",
            directory: Directory.Cache,
          });
          await Promise.all(
            listing.files.map((entry) =>
              Filesystem.deleteFile({
                path: entry.name,
                directory: Directory.Cache,
              }).catch(() => undefined),
            ),
          );
        } catch {
          // Ignore empty cache errors
        }
        return;
      }
      for (const [key, url] of memoryObjectUrls.entries()) {
        if (typeof URL !== "undefined" && URL.revokeObjectURL) {
          URL.revokeObjectURL(url);
        }
        memoryObjectUrls.delete(key);
      }
    },
  };
}

export function personalBestKey(songId: string, difficulty: DifficultyName): string {
  return `${songId}::${difficulty}`;
}

export function shouldReplacePersonalBest(
  existing: PersonalBest | undefined,
  candidate: { accuracyPct: number; maxCombo: number },
): boolean {
  if (!existing) return true;
  if (candidate.accuracyPct > existing.bestAccuracy + 0.001) return true;
  if (
    Math.abs(candidate.accuracyPct - existing.bestAccuracy) <= 0.001 &&
    candidate.maxCombo > existing.bestMaxCombo
  ) {
    return true;
  }
  return false;
}

export function extractDifficultyBadges(smText: string): {
  difficulties: DifficultyBadge[];
  bpm: number;
  durationSec: number;
} {
  const parsed = parseSm(smText);
  const difficulties: DifficultyBadge[] = parsed.charts.map((c) => ({
    difficulty: c.difficulty,
    meter: c.meter,
  }));
  const maxDur = parsed.charts.reduce((acc, c) => Math.max(acc, c.durationSec), 0);
  return {
    difficulties,
    bpm: primaryBpm(parsed.bpms),
    durationSec: maxDur,
  };
}

export function songRelDir(songId: string): string {
  return `${SONGS_DIR}/${songId}`;
}

export class LibraryStore {
  private readonly prefs: PreferencesAdapter;
  private readonly files: SongFileStorageAdapter;

  constructor(
    prefs: PreferencesAdapter = createDefaultPreferencesAdapter(),
    files: SongFileStorageAdapter = createDefaultFileStorageAdapter(),
  ) {
    this.prefs = prefs;
    this.files = files;
  }

  async listUserSongsMeta(): Promise<UserSongMeta[]> {
    const raw = await this.prefs.get(SONGS_INDEX_KEY);
    if (!raw) return [];
    try {
      const parsed = JSON.parse(raw) as UserSongMeta[];
      return Array.isArray(parsed)
        ? parsed.sort((a, b) => b.createdAt - a.createdAt)
        : [];
    } catch {
      return [];
    }
  }

  private async saveUserSongsMeta(list: UserSongMeta[]): Promise<void> {
    await this.prefs.set(SONGS_INDEX_KEY, JSON.stringify(list));
  }

  async saveGeneratedSong(input: {
    id?: string;
    title: string;
    smText: string;
    audioBytes?: Uint8Array;
    audioSourcePath?: string;
    audioSizeBytes?: number;
    audioFilename: string;
    audioMimeType: string;
    bpm?: number;
    bannerData?: Uint8Array | null;
    backgroundData?: Uint8Array | null;
    jacketData?: Uint8Array | null;
    jacketFilename?: string;
    customTitle?: string;
    customSubtitle?: string;
    customJacketBytes?: Uint8Array;
    customJacketFilename?: string;
    createdAt?: number;
  }): Promise<UserSongMeta> {
    const id =
      input.id ??
      `song-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const dir = songRelDir(id);
    const extMatch = input.audioFilename.match(/\.([a-zA-Z0-9]{2,5})$/);
    const audioExt = extMatch ? extMatch[1].toLowerCase() : "mp3";

    const rawTitle =
      input.customTitle?.trim() ||
      input.title.trim() ||
      sanitizeSongName(input.audioFilename);
    const cleanTitle = sanitizeSmTagValue(rawTitle) || sanitizeSongName(input.audioFilename);
    const cleanArtist =
      input.customSubtitle !== undefined
        ? sanitizeSmTagValue(input.customSubtitle)
        : undefined;
    const effectiveArtist =
      cleanArtist !== undefined ? cleanArtist : parseSmTag(input.smText, "ARTIST");

    const smPatch: { title: string; artist?: string } = { title: cleanTitle };
    if (cleanArtist !== undefined) {
      smPatch.artist = cleanArtist;
    }
    const updatedSmText = updateSmMetadata(input.smText, smPatch);

    const parsedMeta = extractDifficultyBadges(updatedSmText);
    const targetAudioPath = `${dir}/audio.${audioExt}`;

    await this.files.writeText(`${dir}/chart.sm`, updatedSmText);

    let audioSizeBytes = input.audioSizeBytes ?? 0;
    if (input.audioSourcePath) {
      await this.files.moveFile(input.audioSourcePath, targetAudioPath);
    } else if (input.audioBytes) {
      await this.files.writeBinary(
        targetAudioPath,
        input.audioBytes,
        input.audioMimeType,
      );
      audioSizeBytes = input.audioBytes.byteLength;
    } else {
      throw new Error("Missing audio data when saving generated song.");
    }

    const hasBanner = Boolean(input.bannerData && input.bannerData.length > 0);
    const hasBackground = Boolean(input.backgroundData && input.backgroundData.length > 0);
    const useCustomJacket = Boolean(
      input.customJacketBytes && input.customJacketBytes.length > 0,
    );
    const chosenJacketBytes = useCustomJacket
      ? input.customJacketBytes
      : input.jacketData;
    const chosenJacketFilename = useCustomJacket
      ? input.customJacketFilename
      : input.jacketFilename;
    const hasJacket = Boolean(chosenJacketBytes && chosenJacketBytes.length > 0);
    const jacketExt = resolveJacketExt(chosenJacketFilename);

    if (hasBanner && input.bannerData) {
      await this.files.writeBinary(`${dir}/banner.png`, input.bannerData, "image/png");
    }
    if (hasBackground && input.backgroundData) {
      await this.files.writeBinary(`${dir}/background.png`, input.backgroundData, "image/png");
    }
    if (hasJacket && chosenJacketBytes) {
      await this.files.writeBinary(
        `${dir}/jacket${jacketExt}`,
        chosenJacketBytes,
        mimeTypeForImageExt(jacketExt),
      );
    }

    const meta: UserSongMeta = {
      id,
      title: cleanTitle,
      ...(effectiveArtist ? { artist: effectiveArtist } : {}),
      bpm: input.bpm && Number.isFinite(input.bpm) ? input.bpm : parsedMeta.bpm,
      durationSec: parsedMeta.durationSec,
      audioFilename: input.audioFilename,
      audioExt,
      audioSizeBytes,
      difficulties: parsedMeta.difficulties,
      hasBanner,
      hasBackground,
      hasJacket,
      jacketFilename: chosenJacketFilename,
      createdAt: input.createdAt ?? Date.now(),
    };

    const existing = await this.listUserSongsMeta();
    const filtered = existing.filter((s) => s.id !== id);
    await this.saveUserSongsMeta([meta, ...filtered]);
    return meta;
  }

  async updateUserSong(
    songId: string,
    patch: {
      title?: string;
      subtitle?: string;
      offsetSec?: number;
      customJacketBytes?: Uint8Array;
      customJacketFilename?: string;
    },
  ): Promise<UserSongMeta | null> {
    const list = await this.listUserSongsMeta();
    const idx = list.findIndex((s) => s.id === songId);
    if (idx === -1) return null;

    const current = list[idx];
    const dir = songRelDir(songId);
    const existingSm = await this.files.readText(`${dir}/chart.sm`);

    const nextTitle =
      patch.title !== undefined
        ? sanitizeSmTagValue(patch.title) || current.title
        : current.title;
    const nextArtist =
      patch.subtitle !== undefined
        ? sanitizeSmTagValue(patch.subtitle)
        : current.artist;

    if (existingSm !== null) {
      const updatedSm = updateSmMetadata(existingSm, {
        ...(patch.title !== undefined ? { title: nextTitle } : {}),
        ...(patch.subtitle !== undefined ? { artist: nextArtist ?? "" } : {}),
        ...(patch.offsetSec !== undefined ? { offsetSec: patch.offsetSec } : {}),
      });
      if (updatedSm !== existingSm) {
        await this.files.writeText(`${dir}/chart.sm`, updatedSm);
      }
    }

    let hasJacket = current.hasJacket;
    let jacketFilename = current.jacketFilename;

    if (patch.customJacketBytes && patch.customJacketBytes.byteLength > 0) {
      const oldExt = resolveJacketExt(current.jacketFilename);
      const nextExt = resolveJacketExt(patch.customJacketFilename);
      if (current.hasJacket && oldExt !== nextExt) {
        await this.files.deleteFile(`${dir}/jacket${oldExt}`);
      }
      await this.files.writeBinary(
        `${dir}/jacket${nextExt}`,
        patch.customJacketBytes,
        mimeTypeForImageExt(nextExt),
      );
      hasJacket = true;
      jacketFilename = patch.customJacketFilename || `jacket${nextExt}`;
    }

    const updatedMeta: UserSongMeta = {
      ...current,
      title: nextTitle,
      hasJacket,
      jacketFilename,
    };
    if (nextArtist) {
      updatedMeta.artist = nextArtist;
    } else {
      delete updatedMeta.artist;
    }

    const nextList = [...list];
    nextList[idx] = updatedMeta;
    await this.saveUserSongsMeta(nextList);
    return updatedMeta;
  }

  async loadUserSongForPlay(meta: UserSongMeta): Promise<LibrarySong | null> {
    const dir = songRelDir(meta.id);
    const smText = await this.files.readText(`${dir}/chart.sm`);
    if (!smText) return null;

    const audioUrl = await this.files.getPlayableUrl(
      `${dir}/audio.${meta.audioExt}`,
      `audio/${meta.audioExt === "mp3" ? "mpeg" : meta.audioExt}`,
    );
    const jacketExt = resolveJacketExt(meta.jacketFilename);
    const jacketUrl = meta.hasJacket
      ? await this.files.getPlayableUrl(
          `${dir}/jacket${jacketExt}`,
          mimeTypeForImageExt(jacketExt),
        )
      : undefined;
    const bannerUrl = meta.hasBanner
      ? await this.files.getPlayableUrl(`${dir}/banner.png`, "image/png")
      : jacketUrl;
    const backgroundUrl = meta.hasBackground
      ? await this.files.getPlayableUrl(`${dir}/background.png`, "image/png")
      : undefined;

    return {
      id: meta.id,
      title: meta.title,
      subtitle: meta.artist?.trim() || "Saved offline",
      bpm: meta.bpm,
      durationSec: meta.durationSec,
      isStarter: false,
      audioUrl,
      audioFilename: meta.audioFilename,
      bannerUrl,
      backgroundUrl,
      jacketUrl,
      difficulties: meta.difficulties,
      smText,
      audioSizeBytes: meta.audioSizeBytes,
      hasJacket: meta.hasJacket,
      jacketFilename: meta.jacketFilename,
      createdAt: meta.createdAt,
    };
  }

  async loadUserSongExportBlobs(songId: string): Promise<{
    audioBytes: Uint8Array | null;
    bannerBytes: Uint8Array | null;
    backgroundBytes: Uint8Array | null;
    jacketBytes: Uint8Array | null;
  }> {
    const list = await this.listUserSongsMeta();
    const meta = list.find((s) => s.id === songId);
    if (!meta) {
      return { audioBytes: null, bannerBytes: null, backgroundBytes: null, jacketBytes: null };
    }
    const dir = songRelDir(meta.id);
    const jacketExt = resolveJacketExt(meta.jacketFilename);
    const [audioBytes, bannerBytes, backgroundBytes, jacketBytes] = await Promise.all([
      this.files.readBinary(`${dir}/audio.${meta.audioExt}`),
      meta.hasBanner ? this.files.readBinary(`${dir}/banner.png`) : Promise.resolve(null),
      meta.hasBackground ? this.files.readBinary(`${dir}/background.png`) : Promise.resolve(null),
      meta.hasJacket ? this.files.readBinary(`${dir}/jacket${jacketExt}`) : Promise.resolve(null),
    ]);
    return { audioBytes, bannerBytes, backgroundBytes, jacketBytes };
  }

  async clearPersonalBestsForSong(songId: string): Promise<void> {
    const bests = await this.getAllPersonalBests();
    let changed = false;
    const prefix = `${songId}::`;
    for (const key of Object.keys(bests)) {
      if (key.startsWith(prefix)) {
        delete bests[key];
        changed = true;
      }
    }
    if (changed) {
      await this.prefs.set(PERSONAL_BESTS_KEY, JSON.stringify(bests));
    }
  }

  async deleteUserSong(songId: string): Promise<void> {
    const list = await this.listUserSongsMeta();
    const next = list.filter((s) => s.id !== songId);
    await this.saveUserSongsMeta(next);
    await this.files.deleteDir(songRelDir(songId));
    await this.clearPersonalBestsForSong(songId);
  }

  async getAllPersonalBests(): Promise<Record<string, PersonalBest>> {
    const raw = await this.prefs.get(PERSONAL_BESTS_KEY);
    if (!raw) return {};
    try {
      const parsed = JSON.parse(raw) as Record<string, PersonalBest>;
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch {
      return {};
    }
  }

  async recordPersonalBest(input: {
    songId: string;
    difficulty: DifficultyName;
    accuracyPct: number;
    grade: LetterGrade;
    maxCombo: number;
    updatedAt?: number;
  }): Promise<{ updated: boolean; best: PersonalBest }> {
    const all = await this.getAllPersonalBests();
    const key = personalBestKey(input.songId, input.difficulty);
    const prev = all[key];
    if (!shouldReplacePersonalBest(prev, input)) {
      return { updated: false, best: prev };
    }
    const next: PersonalBest = {
      bestAccuracy: Math.round(input.accuracyPct * 10) / 10,
      bestGrade: input.grade,
      bestMaxCombo: input.maxCombo,
      updatedAt: input.updatedAt ?? Date.now(),
    };
    all[key] = next;
    await this.prefs.set(PERSONAL_BESTS_KEY, JSON.stringify(all));
    return { updated: true, best: next };
  }

  async getStorageUsageBytes(): Promise<number> {
    const list = await this.listUserSongsMeta();
    return list.reduce((sum, s) => sum + (s.audioSizeBytes || 0), 0);
  }

  async savePendingAudio(jobId: string, bytes: Uint8Array, ext: string): Promise<string> {
    const relPath = `pending/${jobId}.${ext}`;
    await this.files.writeBinary(relPath, bytes);
    return relPath;
  }

  async hasPendingAudio(relPath: string): Promise<boolean> {
    return this.files.fileExists(relPath);
  }

  async readPendingAudio(relPath: string): Promise<Uint8Array | null> {
    return this.files.readBinary(relPath);
  }

  async deletePendingAudio(relPath: string): Promise<void> {
    await this.files.deleteFile(relPath);
  }

  async clearCache(): Promise<void> {
    await this.files.clearCache();
  }
}

export function resolveSampleAssetUrl(url: string): string {
  return url.startsWith("/") ? `.${url}` : url;
}

export async function loadStarterLibrarySongs(
  fetchImpl: typeof fetch = fetch,
): Promise<LibrarySong[]> {
  const creditsRes = await fetchImpl("./samples/credits.json");
  if (!creditsRes.ok) {
    throw new Error("Could not load starter track catalog.");
  }
  const credits = (await creditsRes.json()) as StarterTrackCredit[];

  const songs = await Promise.all(
    credits.map(async (item): Promise<LibrarySong> => {
      const smPath = resolveSampleAssetUrl(item.smUrl);
      const audioPath = resolveSampleAssetUrl(item.audioUrl);
      const bannerPath = resolveSampleAssetUrl(item.bannerUrl);
      const bgPath = resolveSampleAssetUrl(item.backgroundUrl);
      const jacketUrl = item.jacketUrl
        ? resolveSampleAssetUrl(item.jacketUrl)
        : undefined;

      const smRes = await fetchImpl(smPath);
      const smText = smRes.ok ? await smRes.text() : "";
      const meta = smText
        ? extractDifficultyBadges(smText)
        : { difficulties: [], bpm: item.bpm, durationSec: item.durationSec };

      return {
        id: item.id,
        title: item.title,
        subtitle: item.genre,
        bpm: item.bpm || meta.bpm,
        durationSec: item.durationSec || meta.durationSec,
        isStarter: true,
        audioUrl: audioPath,
        audioFilename: `${item.id}.mp3`,
        bannerUrl: bannerPath,
        backgroundUrl: bgPath,
        jacketUrl,
        difficulties: meta.difficulties,
        smText,
        license: item.license,
      };
    }),
  );

  return songs;
}

export const libraryStore = new LibraryStore();
