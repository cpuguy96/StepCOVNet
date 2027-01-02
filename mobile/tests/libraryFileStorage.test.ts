import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

let nativePlatform = false;
const mockReaddir = vi.fn();
const mockDeleteFile = vi.fn();
const mockRmdir = vi.fn();
const mockStat = vi.fn();
const mockGetUri = vi.fn();
const mockRename = vi.fn();

vi.mock("@capacitor/core", () => ({
  Capacitor: {
    isNativePlatform: () => nativePlatform,
    convertFileSrc: (uri: string) => uri,
  },
}));

vi.mock("@capacitor/filesystem", () => ({
  Directory: { Cache: "CACHE", Data: "DATA" },
  Filesystem: {
    readdir: (...args: unknown[]) => mockReaddir(...args),
    deleteFile: (...args: unknown[]) => mockDeleteFile(...args),
    rmdir: (...args: unknown[]) => mockRmdir(...args),
    stat: (...args: unknown[]) => mockStat(...args),
    getUri: (...args: unknown[]) => mockGetUri(...args),
    rename: (...args: unknown[]) => mockRename(...args),
  },
}));

import { createDefaultFileStorageAdapter } from "../src/services/libraryFileStorage";

function createFakeIndexedDb() {
  const storeMap = new Map<string, Uint8Array>();
  let openCount = 0;
  let closeCount = 0;
  let lastDb: {
    onclose: (() => void) | null;
    onversionchange: (() => void) | null;
    close: () => void;
    objectStoreNames: { contains: (name: string) => boolean };
    createObjectStore: (name: string) => void;
    transaction: (storeName: string, mode: string) => unknown;
  } | null = null;

  const factory = {
    open: () => {
      openCount += 1;
      const req: {
        result: typeof lastDb;
        onupgradeneeded: (() => void) | null;
        onsuccess: (() => void) | null;
        onerror: (() => void) | null;
        onblocked: (() => void) | null;
      } = {
        result: null,
        onupgradeneeded: null,
        onsuccess: null,
        onerror: null,
        onblocked: null,
      };
      const db = {
        onclose: null as (() => void) | null,
        onversionchange: null as (() => void) | null,
        close: () => {
          closeCount += 1;
        },
        objectStoreNames: {
          contains: () => true,
        },
        createObjectStore: () => {},
        transaction: () => {
          const tx: {
            oncomplete: (() => void) | null;
            onerror: (() => void) | null;
            onabort: (() => void) | null;
            objectStore: () => unknown;
          } = {
            oncomplete: null,
            onerror: null,
            onabort: null,
            objectStore: () => ({
              put: (val: Uint8Array, key: string) => {
                storeMap.set(key, new Uint8Array(val));
                queueMicrotask(() => tx.oncomplete?.());
              },
              get: (key: string) => {
                const getReq: {
                  result: Uint8Array | undefined;
                  onsuccess: (() => void) | null;
                  onerror: (() => void) | null;
                } = {
                  result: storeMap.get(key),
                  onsuccess: null,
                  onerror: null,
                };
                queueMicrotask(() => getReq.onsuccess?.());
                return getReq;
              },
              delete: (key: string) => {
                storeMap.delete(key);
                queueMicrotask(() => tx.oncomplete?.());
              },
              openCursor: () => {
                const keys = Array.from(storeMap.keys());
                let idx = 0;
                const cursorReq: {
                  result: unknown;
                  onsuccess: (() => void) | null;
                } = {
                  result: null,
                  onsuccess: null,
                };
                const step = () => {
                  if (idx >= keys.length) {
                    cursorReq.result = null;
                    cursorReq.onsuccess?.();
                    tx.oncomplete?.();
                    return;
                  }
                  const key = keys[idx++];
                  cursorReq.result = {
                    key,
                    delete: () => storeMap.delete(key),
                    continue: () => queueMicrotask(step),
                  };
                  cursorReq.onsuccess?.();
                };
                queueMicrotask(step);
                return cursorReq;
              },
            }),
          };
          return tx;
        },
      };
      req.result = db;
      lastDb = db;
      queueMicrotask(() => {
        req.onupgradeneeded?.();
        req.onsuccess?.();
      });
      return req;
    },
  };

  return {
    factory,
    storeMap,
    getOpenCount: () => openCount,
    getCloseCount: () => closeCount,
    getLastDb: () => lastDb,
  };
}

describe("libraryFileStorage", () => {
  beforeEach(() => {
    nativePlatform = false;
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("deleteFile deletes only the exact key in IndexedDB without wiping prefix-matching siblings", async () => {
    const idb = createFakeIndexedDb();
    vi.stubGlobal("indexedDB", idb.factory);
    const adapter = createDefaultFileStorageAdapter();

    await adapter.writeBinary("pending/staging-1", new Uint8Array([1, 2]));
    await adapter.writeBinary("pending/staging-1-jacket", new Uint8Array([3, 4]));
    await adapter.writeBinary("pending/staging-10", new Uint8Array([5, 6]));

    await adapter.deleteFile("pending/staging-1");

    expect(idb.storeMap.has("pending/staging-1")).toBe(false);
    expect(idb.storeMap.has("pending/staging-1-jacket")).toBe(true);
    expect(idb.storeMap.has("pending/staging-10")).toBe(true);
    expect(await adapter.readBinary("pending/staging-1")).toBeNull();
    expect(await adapter.readBinary("pending/staging-1-jacket")).toEqual(
      new Uint8Array([3, 4]),
    );
    expect(await adapter.readBinary("pending/staging-10")).toEqual(
      new Uint8Array([5, 6]),
    );

    // Cleanup remaining keys from shared in-memory map
    await adapter.deleteDir("pending");
  });

  it("caches and reuses the IndexedDB handle across calls and resets on versionchange/close", async () => {
    const idb = createFakeIndexedDb();
    vi.stubGlobal("indexedDB", idb.factory);
    const adapter = createDefaultFileStorageAdapter();

    await adapter.writeBinary("cache-test/a", new Uint8Array([9]));
    await adapter.writeBinary("cache-test/b", new Uint8Array([8]));
    await adapter.deleteFile("cache-test/a");
    expect(idb.getOpenCount()).toBe(1);

    // Simulate versionchange from another tab -> closes and invalidates cache
    idb.getLastDb()?.onversionchange?.();
    expect(idb.getCloseCount()).toBe(1);

    await adapter.deleteFile("cache-test/b");
    expect(idb.getOpenCount()).toBe(2);

    // Simulate unexpected DB close -> next call reopens cleanly
    idb.getLastDb()?.onclose?.();
    await adapter.writeText("cache-test/c", "ok");
    expect(idb.getOpenCount()).toBe(3);

    await adapter.deleteDir("cache-test");
  });

  it("preserves file when moveFile is called with identical source and destination paths", async () => {
    const idb = createFakeIndexedDb();
    vi.stubGlobal("indexedDB", idb.factory);
    const adapter = createDefaultFileStorageAdapter();

    await adapter.writeBinary("same/file.mp3", new Uint8Array([7, 7]));
    const uri = await adapter.moveFile("same/file.mp3", "same/file.mp3");
    expect(uri).toBe("idb://same/file.mp3");
    expect(await adapter.readBinary("same/file.mp3")).toEqual(
      new Uint8Array([7, 7]),
    );

    await adapter.deleteDir("same");
  });

  it("native clearCache removes nested directories with rmdir(recursive: true) and files with deleteFile", async () => {
    nativePlatform = true;
    mockReaddir.mockResolvedValueOnce({
      files: [
        { name: "export-tmp", type: "directory" },
        { name: "song.zip", type: "file" },
      ],
    });
    mockRmdir.mockResolvedValue(undefined);
    mockDeleteFile.mockResolvedValue(undefined);

    const adapter = createDefaultFileStorageAdapter();
    await adapter.clearCache();

    expect(mockRmdir).toHaveBeenCalledWith({
      path: "export-tmp",
      directory: "CACHE",
      recursive: true,
    });
    expect(mockDeleteFile).toHaveBeenCalledWith({
      path: "song.zip",
      directory: "CACHE",
    });
  });
});
