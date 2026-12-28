import { Preferences } from "@capacitor/preferences";
import type { AppSettings } from "../types/song";

export const MIN_AUDIO_OFFSET_MS = -250;
export const MAX_AUDIO_OFFSET_MS = 250;
export const DEFAULT_AUDIO_OFFSET_MS = 0;

const SETTINGS_KEY = "sc_mobile_settings_v1";

export const DEFAULT_SETTINGS: AppSettings = {
  audioOffsetMs: DEFAULT_AUDIO_OFFSET_MS,
  hapticsEnabled: true,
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

export class SettingsStore {
  private readonly prefs: PreferencesAdapter;

  constructor(prefs: PreferencesAdapter = createDefaultPreferencesAdapter()) {
    this.prefs = prefs;
  }

  async load(): Promise<AppSettings> {
    const raw = await this.prefs.get(SETTINGS_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    try {
      const parsed = JSON.parse(raw) as Partial<AppSettings>;
      return {
        audioOffsetMs: clampAudioOffsetMs(
          parsed.audioOffsetMs ?? DEFAULT_AUDIO_OFFSET_MS,
        ),
        hapticsEnabled:
          typeof parsed.hapticsEnabled === "boolean"
            ? parsed.hapticsEnabled
            : true,
      };
    } catch {
      return { ...DEFAULT_SETTINGS };
    }
  }

  async save(next: AppSettings): Promise<AppSettings> {
    const normalized: AppSettings = {
      audioOffsetMs: clampAudioOffsetMs(next.audioOffsetMs),
      hapticsEnabled: Boolean(next.hapticsEnabled),
    };
    await this.prefs.set(SETTINGS_KEY, JSON.stringify(normalized));
    return normalized;
  }

  async setAudioOffsetMs(value: number): Promise<AppSettings> {
    const cur = await this.load();
    return this.save({ ...cur, audioOffsetMs: value });
  }

  async setHapticsEnabled(enabled: boolean): Promise<AppSettings> {
    const cur = await this.load();
    return this.save({ ...cur, hapticsEnabled: enabled });
  }
}

export const settingsStore = new SettingsStore();
