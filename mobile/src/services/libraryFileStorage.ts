import { Capacitor } from "@capacitor/core";
import { Directory, Filesystem } from "@capacitor/filesystem";
import { base64ToUint8Array } from "@chart/SmPackager";
import { ALLOWED_AUDIO_EXTENSIONS, type AllowedAudioExt } from "./audioValidate";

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
const SAFE_PATH_SEGMENT_RE = /^[a-zA-Z0-9._-]+$/;
const SAFE_PENDING_EXT_RE = /^[a-zA-Z0-9]{2,5}$/;

export function isSafePathSegment(value: unknown): value is string {
  if (typeof value !== "string") return false;
  const trimmed = value.trim();
  return (
    trimmed.length > 0 &&
    trimmed === value &&
    trimmed !== "." &&
    trimmed !== ".." &&
    !trimmed.includes("..") &&
    SAFE_PATH_SEGMENT_RE.test(trimmed)
  );
}

export function isSafePendingRelPath(relPath: unknown): relPath is string {
  if (typeof relPath !== "string") return false;
  if (!relPath.startsWith("pending/") || relPath.includes("\\")) return false;
  return isSafePathSegment(relPath.slice("pending/".length));
}

export function normalizePendingExt(ext: string): string | null {
  const cleaned = ext.trim().replace(/^\./, "").toLowerCase();
  return SAFE_PENDING_EXT_RE.test(cleaned) ? cleaned : null;
}

export function normalizeStoredAudioExt(ext: unknown): AllowedAudioExt {
  if (typeof ext === "string") {
    const cleaned = ext.trim().replace(/^\./, "").toLowerCase();
    if ((ALLOWED_AUDIO_EXTENSIONS as readonly string[]).includes(cleaned)) {
      return cleaned as AllowedAudioExt;
    }
  }
  return "mp3";
}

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

let cachedWebDbPromise: Promise<IDBDatabase | null> | null = null;
let cachedIndexedDbFactory: IDBFactory | null = null;

function resetCachedWebDb(): void {
  cachedWebDbPromise = null;
  cachedIndexedDbFactory = null;
}

function openWebDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === "undefined") return Promise.resolve(null);
  const factory = indexedDB;
  if (cachedWebDbPromise && cachedIndexedDbFactory === factory) {
    return cachedWebDbPromise;
  }
  const pending = new Promise<IDBDatabase | null>((resolve) => {
    let req: IDBOpenDBRequest;
    try {
      req = factory.open(IDB_NAME, 1);
    } catch {
      if (cachedWebDbPromise === pending) resetCachedWebDb();
      resolve(null);
      return;
    }
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => {
      const db = req.result;
      db.onclose = () => {
        if (cachedWebDbPromise === pending) resetCachedWebDb();
      };
      db.onversionchange = () => {
        if (cachedWebDbPromise === pending) resetCachedWebDb();
        try {
          db.close();
        } catch {
          // Ignore close errors during version change
        }
      };
      resolve(db);
    };
    req.onerror = () => {
      if (cachedWebDbPromise === pending) resetCachedWebDb();
      resolve(null);
    };
    req.onblocked = () => {
      if (cachedWebDbPromise === pending) resetCachedWebDb();
      resolve(null);
    };
  });
  cachedIndexedDbFactory = factory;
  cachedWebDbPromise = pending;
  return pending;
}

async function idbPut(key: string, bytes: Uint8Array): Promise<boolean> {
  const db = await openWebDb();
  if (!db) return false;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).put(bytes, key);
      tx.oncomplete = () => resolve(true);
      tx.onerror = () => resolve(false);
      tx.onabort = () => resolve(false);
    } catch {
      resetCachedWebDb();
      resolve(false);
    }
  });
}

async function idbGet(key: string): Promise<Uint8Array | null> {
  const db = await openWebDb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, "readonly");
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = () => {
        const val = req.result;
        if (val instanceof Uint8Array) resolve(val);
        else if (val instanceof ArrayBuffer) resolve(new Uint8Array(val));
        else resolve(null);
      };
      req.onerror = () => resolve(null);
      tx.onabort = () => resolve(null);
    } catch {
      resetCachedWebDb();
      resolve(null);
    }
  });
}

async function idbDeleteKey(key: string): Promise<void> {
  const db = await openWebDb();
  if (!db) return;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).delete(key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
      tx.onabort = () => resolve();
    } catch {
      resetCachedWebDb();
      resolve();
    }
  });
}

async function idbDeletePrefix(prefix: string): Promise<void> {
  const db = await openWebDb();
  if (!db) return;
  return new Promise((resolve) => {
    try {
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
      tx.onabort = () => resolve();
    } catch {
      resetCachedWebDb();
      resolve();
    }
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
      revokeUrl(relPath);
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
        if (fromRelPath === toRelPath) {
          await Filesystem.stat({
            path: toRelPath,
            directory: Directory.Data,
          });
          const { uri } = await Filesystem.getUri({
            path: toRelPath,
            directory: Directory.Data,
          });
          return uri;
        }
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
      if (fromRelPath === toRelPath) {
        return `idb://${toRelPath}`;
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
      await idbDeleteKey(relPath);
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
              entry.type === "directory"
                ? Filesystem.rmdir({
                    path: entry.name,
                    directory: Directory.Cache,
                    recursive: true,
                  }).catch(() => undefined)
                : Filesystem.deleteFile({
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
