import { sanitizeSongName } from "@chart/SmPackager";
import { parseSm, primaryBpm, type DifficultyName } from "@chart/SmParser";
import type { LetterGrade } from "@chart/GameEngine";
import type {
  DifficultyBadge,
  LibrarySong,
  PersonalBest,
  StarterTrackCredit,
  UserSongMeta,
} from "../types/song";
import { extractAudioExtension, mimeTypeForAudioExt } from "./audioValidate";
import {
  createDefaultFileStorageAdapter,
  isSafePathSegment,
  isSafePendingRelPath,
  mimeTypeForImageExt,
  normalizePendingExt,
  normalizeStoredAudioExt,
  resolveJacketExt,
  uint8ArrayToBase64,
  type SongFileStorageAdapter,
} from "./libraryFileStorage";
import {
  createDefaultPreferencesAdapter,
  type PreferencesAdapter,
} from "./settingsStore";
import { parseSmTag, sanitizeSmTagValue, updateSmMetadata } from "./smEdit";

export {
  createDefaultFileStorageAdapter,
  isSafePathSegment,
  isSafePendingRelPath,
  mimeTypeForImageExt,
  resolveJacketExt,
  uint8ArrayToBase64,
  type SongFileStorageAdapter,
};

const SONGS_INDEX_KEY = "sc_mobile_songs_v1";
const PERSONAL_BESTS_KEY = "sc_mobile_best_scores_v1";
const SONGS_DIR = "songs";
const UNSAFE_OBJECT_KEYS = new Set(["__proto__", "constructor", "prototype"]);

const isPosFinite = (v: unknown): v is number =>
  typeof v === "number" && Number.isFinite(v) && v > 0;
const isNonNegFinite = (v: unknown): v is number =>
  typeof v === "number" && Number.isFinite(v) && v >= 0;

export function personalBestKey(songId: string, difficulty: DifficultyName): string {
  return `${songId}::${difficulty}`;
}

export function shouldReplacePersonalBest(
  existing: PersonalBest | undefined,
  candidate: { accuracyPct: number; maxCombo: number },
): boolean {
  if (!Number.isFinite(candidate.accuracyPct) || !Number.isFinite(candidate.maxCombo)) {
    return false;
  }
  const candAcc = Math.min(100, Math.max(0, candidate.accuracyPct));
  const candCombo = Math.max(0, Math.floor(candidate.maxCombo));
  if (
    !existing ||
    !Number.isFinite(existing.bestAccuracy) ||
    existing.bestAccuracy < 0 ||
    existing.bestAccuracy > 100 ||
    !Number.isFinite(existing.bestMaxCombo) ||
    existing.bestMaxCombo < 0
  ) {
    return true;
  }
  if (candAcc > existing.bestAccuracy + 0.001) return true;
  return Math.abs(candAcc - existing.bestAccuracy) <= 0.001 && candCombo > existing.bestMaxCombo;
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
  if (!isSafePathSegment(songId)) {
    throw new Error("Invalid song identifier.");
  }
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
      const parsed = JSON.parse(raw) as unknown;
      if (!Array.isArray(parsed)) return [];
      return parsed
        .filter((item): item is UserSongMeta => {
          if (!item || typeof item !== "object" || Array.isArray(item)) return false;
          const rec = item as Partial<UserSongMeta>;
          return (
            isSafePathSegment(rec.id) &&
            typeof rec.title === "string" &&
            Array.isArray(rec.difficulties)
          );
        })
        .sort(
          (a, b) =>
            (Number.isFinite(b.createdAt) ? b.createdAt : 0) -
            (Number.isFinite(a.createdAt) ? a.createdAt : 0),
        );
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
    const audioExt = extractAudioExtension(input.audioFilename) ?? "mp3";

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

    if (input.audioSourcePath && !isSafePendingRelPath(input.audioSourcePath)) {
      throw new Error("Invalid pending file path.");
    }
    if (!input.audioSourcePath && !input.audioBytes) {
      throw new Error("Missing audio data when saving generated song.");
    }

    await this.files.writeText(`${dir}/chart.sm`, updatedSmText);

    let audioSizeBytes = isNonNegFinite(input.audioSizeBytes) ? input.audioSizeBytes : 0;
    if (input.audioSourcePath) {
      await this.files.moveFile(input.audioSourcePath, targetAudioPath);
    } else if (input.audioBytes) {
      await this.files.writeBinary(
        targetAudioPath,
        input.audioBytes,
        input.audioMimeType,
      );
      audioSizeBytes = input.audioBytes.byteLength;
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
      bpm: isPosFinite(input.bpm) ? input.bpm : parsedMeta.bpm,
      durationSec: parsedMeta.durationSec,
      audioFilename: input.audioFilename,
      audioExt,
      audioSizeBytes,
      difficulties: parsedMeta.difficulties,
      hasBanner,
      hasBackground,
      hasJacket,
      jacketFilename: chosenJacketFilename,
      createdAt: isPosFinite(input.createdAt) ? input.createdAt : Date.now(),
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
        ...(typeof patch.offsetSec === "number" && Number.isFinite(patch.offsetSec)
          ? { offsetSec: patch.offsetSec }
          : {}),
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

    const safeAudioExt = normalizeStoredAudioExt(meta.audioExt);
    const audioUrl = await this.files.getPlayableUrl(
      `${dir}/audio.${safeAudioExt}`,
      mimeTypeForAudioExt(safeAudioExt),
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
    const safeAudioExt = normalizeStoredAudioExt(meta.audioExt);
    const jacketExt = resolveJacketExt(meta.jacketFilename);
    const [audioBytes, bannerBytes, backgroundBytes, jacketBytes] = await Promise.all([
      this.files.readBinary(`${dir}/audio.${safeAudioExt}`),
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
      const parsed = JSON.parse(raw) as unknown;
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
      const clean: Record<string, PersonalBest> = {};
      for (const [key, val] of Object.entries(parsed as Record<string, unknown>)) {
        if (UNSAFE_OBJECT_KEYS.has(key) || !val || typeof val !== "object" || Array.isArray(val)) {
          continue;
        }
        const pb = val as Partial<PersonalBest>;
        if (
          typeof pb.bestAccuracy === "number" &&
          Number.isFinite(pb.bestAccuracy) &&
          pb.bestAccuracy >= 0 &&
          pb.bestAccuracy <= 100 &&
          isNonNegFinite(pb.bestMaxCombo) &&
          typeof pb.bestGrade === "string" &&
          pb.bestGrade.trim().length > 0 &&
          isNonNegFinite(pb.updatedAt)
        ) {
          clean[key] = pb as PersonalBest;
        }
      }
      return clean;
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
    const updatedAt = isPosFinite(input.updatedAt) ? input.updatedAt : Date.now();
    if (!Number.isFinite(input.accuracyPct) || !Number.isFinite(input.maxCombo)) {
      return {
        updated: false,
        best: prev ?? { bestAccuracy: 0, bestGrade: input.grade, bestMaxCombo: 0, updatedAt },
      };
    }
    const safeAcc = Math.min(100, Math.max(0, input.accuracyPct));
    const safeCombo = Math.max(0, Math.floor(input.maxCombo));
    if (!shouldReplacePersonalBest(prev, { accuracyPct: safeAcc, maxCombo: safeCombo })) {
      return { updated: false, best: prev };
    }
    const next: PersonalBest = {
      bestAccuracy: Math.round(safeAcc * 10) / 10,
      bestGrade: input.grade,
      bestMaxCombo: safeCombo,
      updatedAt,
    };
    all[key] = next;
    await this.prefs.set(PERSONAL_BESTS_KEY, JSON.stringify(all));
    return { updated: true, best: next };
  }

  async getStorageUsageBytes(): Promise<number> {
    const list = await this.listUserSongsMeta();
    return list.reduce((sum, s) => sum + (isPosFinite(s.audioSizeBytes) ? s.audioSizeBytes : 0), 0);
  }

  async savePendingAudio(jobId: string, bytes: Uint8Array, ext: string): Promise<string> {
    const cleanExt = normalizePendingExt(ext);
    if (!isSafePathSegment(jobId) || !cleanExt) {
      throw new Error("Invalid pending file path.");
    }
    const relPath = `pending/${jobId}.${cleanExt}`;
    await this.files.writeBinary(relPath, bytes);
    return relPath;
  }

  async hasPendingAudio(relPath: string): Promise<boolean> {
    if (!isSafePendingRelPath(relPath)) return false;
    return this.files.fileExists(relPath);
  }

  async readPendingAudio(relPath: string): Promise<Uint8Array | null> {
    if (!isSafePendingRelPath(relPath)) return null;
    return this.files.readBinary(relPath);
  }

  async deletePendingAudio(relPath: string): Promise<void> {
    if (!isSafePendingRelPath(relPath)) return;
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
  const credits = (await creditsRes.json()) as unknown;
  if (!Array.isArray(credits)) {
    throw new Error("Could not load starter track catalog.");
  }

  const songs = await Promise.all(
    (credits as StarterTrackCredit[]).map(async (item): Promise<LibrarySong> => {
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
        : { difficulties: [], bpm: 120, durationSec: 0 };

      return {
        id: item.id,
        title: item.title,
        subtitle: item.genre,
        bpm: isPosFinite(item.bpm) ? item.bpm : meta.bpm,
        durationSec: isPosFinite(item.durationSec) ? item.durationSec : meta.durationSec,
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
