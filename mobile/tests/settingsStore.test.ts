import { describe, expect, it } from "vitest";
import {
  DEFAULT_SETTINGS,
  MAX_AUDIO_OFFSET_MS,
  MAX_SCROLL_SPEED,
  MIN_AUDIO_OFFSET_MS,
  MIN_SCROLL_SPEED,
  SettingsStore,
  clampAudioOffsetMs,
  clampScrollSpeed,
  normalizeScrollDirection,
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

  it("clamps scroll speed to 0.5..3.0 in 0.25 steps and normalizes direction", () => {
    expect(clampScrollSpeed(0.1)).toBe(MIN_SCROLL_SPEED);
    expect(clampScrollSpeed(9.9)).toBe(MAX_SCROLL_SPEED);
    expect(clampScrollSpeed(1.37)).toBe(1.25);
    expect(clampScrollSpeed(1.38)).toBe(1.5);
    expect(clampScrollSpeed(Number.NaN)).toBe(1.0);
    expect(normalizeScrollDirection("up")).toBe("up");
    expect(normalizeScrollDirection("down")).toBe("down");
    expect(normalizeScrollDirection("sideways")).toBe("down");
  });

  it("returns default settings when storage is empty or corrupted", async () => {
    const prefs = createMemoryPrefs();
    const store = new SettingsStore(prefs);
    expect(await store.load()).toEqual(DEFAULT_SETTINGS);
    expect(DEFAULT_SETTINGS.scrollDirection).toBe("down");
    expect(DEFAULT_SETTINGS.scrollSpeed).toBe(1.0);

    await prefs.set("sc_mobile_settings_v1", "{bad-json");
    expect(await store.load()).toEqual(DEFAULT_SETTINGS);

    for (const badPayload of ["[]", "null", "42", '"text"']) {
      await prefs.set("sc_mobile_settings_v1", badPayload);
      expect(await store.load()).toEqual(DEFAULT_SETTINGS);
    }
  });

  it("is backward-compatible with older saved JSON missing scroll preferences", async () => {
    const prefs = createMemoryPrefs();
    await prefs.set(
      "sc_mobile_settings_v1",
      JSON.stringify({ audioOffsetMs: -40, hapticsEnabled: false }),
    );
    const store = new SettingsStore(prefs);
    expect(await store.load()).toEqual({
      audioOffsetMs: -40,
      hapticsEnabled: false,
      scrollDirection: "down",
      scrollSpeed: 1.0,
    });
  });

  it("persists offset, haptics, scroll direction, and scroll speed updates with clamping", async () => {
    const store = new SettingsStore(createMemoryPrefs());
    const savedOffset = await store.setAudioOffsetMs(320);
    expect(savedOffset).toEqual({
      audioOffsetMs: 250,
      hapticsEnabled: true,
      scrollDirection: "down",
      scrollSpeed: 1.0,
    });

    const savedHaptics = await store.setHapticsEnabled(false);
    expect(savedHaptics.hapticsEnabled).toBe(false);

    const savedDir = await store.setScrollDirection("up");
    expect(savedDir.scrollDirection).toBe("up");

    const savedSpeed = await store.setScrollSpeed(4.5);
    expect(savedSpeed.scrollSpeed).toBe(3.0);

    const reloaded = await store.load();
    expect(reloaded).toEqual({
      audioOffsetMs: 250,
      hapticsEnabled: false,
      scrollDirection: "up",
      scrollSpeed: 3.0,
    });
  });

  it("serializes concurrent partial updates so rapid taps never overwrite each other", async () => {
    const map = new Map<string, string>();
    const slowPrefs: PreferencesAdapter = {
      async get(key) {
        await new Promise((r) => setTimeout(r, 5));
        return map.get(key) ?? null;
      },
      async set(key, value) {
        await new Promise((r) => setTimeout(r, 5));
        map.set(key, value);
      },
      async remove(key) {
        map.delete(key);
      },
    };
    const store = new SettingsStore(slowPrefs);
    await Promise.all([
      store.setScrollSpeed(2.25),
      store.setAudioOffsetMs(-35),
      store.setScrollDirection("up"),
      store.setHapticsEnabled(false),
    ]);
    expect(await store.load()).toEqual({
      audioOffsetMs: -35,
      hapticsEnabled: false,
      scrollDirection: "up",
      scrollSpeed: 2.25,
    });
  });
});
