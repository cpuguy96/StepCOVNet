import { describe, expect, it } from "vitest";
import {
  DEFAULT_SETTINGS,
  MAX_AUDIO_OFFSET_MS,
  MIN_AUDIO_OFFSET_MS,
  SettingsStore,
  clampAudioOffsetMs,
  type PreferencesAdapter,
} from "../src/services/settingsStore";

function createMemoryPrefs(): PreferencesAdapter {
  const map = new Map<string, string>();
  return {
    async get(key) {
      return map.get(key) ?? null;
    },
    async set(key, value) {
      map.set(key, value);
    },
    async remove(key) {
      map.delete(key);
    },
  };
}

describe("settingsStore", () => {
  it("clamps audio offsets to -250..+250 and rounds to nearest integer", () => {
    expect(clampAudioOffsetMs(-999)).toBe(MIN_AUDIO_OFFSET_MS);
    expect(clampAudioOffsetMs(999)).toBe(MAX_AUDIO_OFFSET_MS);
    expect(clampAudioOffsetMs(12.6)).toBe(13);
    expect(clampAudioOffsetMs(-14.4)).toBe(-14);
    expect(clampAudioOffsetMs(Number.NaN)).toBe(0);
    expect(clampAudioOffsetMs(Number.POSITIVE_INFINITY)).toBe(0);
  });

  it("returns default settings when storage is empty or corrupted", async () => {
    const prefs = createMemoryPrefs();
    const store = new SettingsStore(prefs);
    expect(await store.load()).toEqual(DEFAULT_SETTINGS);

    await prefs.set("sc_mobile_settings_v1", "{bad-json");
    expect(await store.load()).toEqual(DEFAULT_SETTINGS);
  });

  it("persists offset and haptics updates with clamping", async () => {
    const store = new SettingsStore(createMemoryPrefs());
    const savedOffset = await store.setAudioOffsetMs(320);
    expect(savedOffset).toEqual({ audioOffsetMs: 250, hapticsEnabled: true });

    const savedHaptics = await store.setHapticsEnabled(false);
    expect(savedHaptics).toEqual({ audioOffsetMs: 250, hapticsEnabled: false });

    const reloaded = await store.load();
    expect(reloaded).toEqual({ audioOffsetMs: 250, hapticsEnabled: false });
  });
});
