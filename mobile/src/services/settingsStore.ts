import { Preferences } from "@capacitor/preferences";
import type { AppSettings, ScrollDirection } from "../types/song";

export const MIN_AUDIO_OFFSET_MS = -250;
export const MAX_AUDIO_OFFSET_MS = 250;
export const DEFAULT_AUDIO_OFFSET_MS = 0;

export const MIN_SCROLL_SPEED = 0.5;
export const MAX_SCROLL_SPEED = 3.0;
export const SCROLL_SPEED_STEP = 0.25;
export const DEFAULT_SCROLL_SPEED = 1.0;
export const DEFAULT_SCROLL_DIRECTION: ScrollDirection = "down";

const SETTINGS_KEY = "sc_mobile_settings_v1";

export const DEFAULT_SETTINGS: AppSettings = {
  audioOffsetMs: DEFAULT_AUDIO_OFFSET_MS,
  hapticsEnabled: true,
  scrollDirection: DEFAULT_SCROLL_DIRECTION,
  scrollSpeed: DEFAULT_SCROLL_SPEED,
};

export interface PreferencesAdapter {
  get(key: string): Promise<string | null>;
  set(key: string, value: string): Promise<void>;
  remove(key: string): Promise<void>;
}

const memoryFallback = new Map<string, string>();

export function createDefaultPreferencesAdapter(): PreferencesAdapter {
  return {
    async get(key: string) {
      try {
        const res = await Preferences.get({ key });
        return res.value ?? null;
      } catch {
        return memoryFallback.get(key) ?? null;
      }
    },
    async set(key: string, value: string) {
      try {
        await Preferences.set({ key, value });
      } catch {
        memoryFallback.set(key, value);
      }
    },
    async remove(key: string) {
      try {
        await Preferences.remove({ key });
      } catch {
        memoryFallback.delete(key);
      }
    },
  };
}

export function clampAudioOffsetMs(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_AUDIO_OFFSET_MS;
  const rounded = Math.round(value);
  return Math.min(MAX_AUDIO_OFFSET_MS, Math.max(MIN_AUDIO_OFFSET_MS, rounded));
}

export function clampScrollSpeed(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_SCROLL_SPEED;
  const snapped = Math.round(value / SCROLL_SPEED_STEP) * SCROLL_SPEED_STEP;
  return Math.min(MAX_SCROLL_SPEED, Math.max(MIN_SCROLL_SPEED, snapped));
}

export function normalizeScrollDirection(value: unknown): ScrollDirection {
  return value === "up" ? "up" : "down";
}

export class SettingsStore {
  private readonly prefs: PreferencesAdapter;
  private writeQueue: Promise<void> = Promise.resolve();

  constructor(prefs: PreferencesAdapter = createDefaultPreferencesAdapter()) {
    this.prefs = prefs;
  }

  private enqueue<T>(op: () => Promise<T>): Promise<T> {
    const run = this.writeQueue.then(op, op);
    this.writeQueue = run.then(
      () => undefined,
      () => undefined,
    );
    return run;
  }

  async load(): Promise<AppSettings> {
    const raw = await this.prefs.get(SETTINGS_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    try {
      const parsed: unknown = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        return { ...DEFAULT_SETTINGS };
      }
      const rec = parsed as Partial<AppSettings>;
      return {
        audioOffsetMs: clampAudioOffsetMs(
          rec.audioOffsetMs ?? DEFAULT_AUDIO_OFFSET_MS,
        ),
        hapticsEnabled:
          typeof rec.hapticsEnabled === "boolean"
            ? rec.hapticsEnabled
            : true,
        scrollDirection: normalizeScrollDirection(rec.scrollDirection),
        scrollSpeed: clampScrollSpeed(
          rec.scrollSpeed ?? DEFAULT_SCROLL_SPEED,
        ),
      };
    } catch {
      return { ...DEFAULT_SETTINGS };
    }
  }

  private async writeNormalized(next: AppSettings): Promise<AppSettings> {
    const normalized: AppSettings = {
      audioOffsetMs: clampAudioOffsetMs(next.audioOffsetMs),
      hapticsEnabled: Boolean(next.hapticsEnabled),
      scrollDirection: normalizeScrollDirection(next.scrollDirection),
      scrollSpeed: clampScrollSpeed(next.scrollSpeed),
    };
    await this.prefs.set(SETTINGS_KEY, JSON.stringify(normalized));
    return normalized;
  }

  save(next: AppSettings): Promise<AppSettings> {
    return this.enqueue(() => this.writeNormalized(next));
  }

  setAudioOffsetMs(value: number): Promise<AppSettings> {
    return this.enqueue(async () => {
      const cur = await this.load();
      return this.writeNormalized({ ...cur, audioOffsetMs: value });
    });
  }

  setHapticsEnabled(enabled: boolean): Promise<AppSettings> {
    return this.enqueue(async () => {
      const cur = await this.load();
      return this.writeNormalized({ ...cur, hapticsEnabled: enabled });
    });
  }

  setScrollDirection(direction: ScrollDirection): Promise<AppSettings> {
    return this.enqueue(async () => {
      const cur = await this.load();
      return this.writeNormalized({ ...cur, scrollDirection: direction });
    });
  }

  setScrollSpeed(speed: number): Promise<AppSettings> {
    return this.enqueue(async () => {
      const cur = await this.load();
      return this.writeNormalized({ ...cur, scrollSpeed: speed });
    });
  }
}

export const settingsStore = new SettingsStore();
