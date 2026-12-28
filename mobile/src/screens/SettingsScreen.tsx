import { formatSignedOffsetMs, formatSpeed } from "@chart/chartConstants";
import { formatBytes } from "../services/audioValidate";
import {
  DEFAULT_AUDIO_OFFSET_MS,
  MAX_AUDIO_OFFSET_MS,
  MAX_SCROLL_SPEED,
  MIN_AUDIO_OFFSET_MS,
  MIN_SCROLL_SPEED,
  SCROLL_SPEED_STEP,
} from "../services/settingsStore";
import type { AppSettings, ScrollDirection } from "../types/song";

export interface SettingsScreenProps {
  settings: AppSettings;
  storageBytes: number;
  userSongCount: number;
  clearingCache: boolean;
  onChangeOffset: (nextOffsetMs: number) => void;
  onToggleHaptics: (enabled: boolean) => void;
  onChangeScrollDirection: (direction: ScrollDirection) => void;
  onChangeScrollSpeed: (speed: number) => void;
  onClearCache: () => void;
}

export function SettingsScreen({
  settings,
  storageBytes,
  userSongCount,
  clearingCache,
  onChangeOffset,
  onToggleHaptics,
  onChangeScrollDirection,
  onChangeScrollSpeed,
  onClearCache,
}: SettingsScreenProps) {
  return (
    <div className="px-4 pt-safe-top pb-6 max-w-lg mx-auto space-y-5">
      <header className="pt-1">
        <h1 className="text-[20px] font-bold tracking-tight text-[#F8FAFC] leading-tight">
          Settings
        </h1>
        <p className="text-[13px] text-[#94A3B8] mt-0.5">
          Gameplay preferences, timing calibration, and offline storage.
        </p>
      </header>

      {/* Gameplay Preferences */}
      <section
        aria-label="Gameplay settings"
        className="rounded-2xl bg-[#0C1019] border border-white/[0.09] p-4 space-y-4"
      >
        <div>
          <h2 className="text-[15px] font-semibold text-[#F8FAFC]">
            Gameplay
          </h2>
          <p className="text-[13px] text-[#94A3B8] mt-0.5">
            Downscroll drops arrows straight into bottom receptors under your thumbs.
          </p>
        </div>

        <div className="grid grid-cols-2 gap-2">
          {(["down", "up"] as const).map((dir) => {
            const active = settings.scrollDirection === dir;
            return (
              <button
                key={dir}
                type="button"
                aria-pressed={active}
                onClick={() => onChangeScrollDirection(dir)}
                className={`min-h-[48px] rounded-xl border text-[14px] font-semibold transition cursor-pointer ${
                  active
                    ? "bg-[#2563EB]/25 border-[#38BDF8] text-[#F8FAFC]"
                    : "bg-[#131927] border-white/[0.12] text-[#94A3B8]"
                }`}
              >
                {dir === "down" ? "Downscroll" : "Upscroll"}
              </button>
            );
          })}
        </div>

        <div className="flex items-center justify-between gap-3 pt-2 border-t border-white/[0.08]">
          <div>
            <div className="text-[14px] font-semibold text-[#E2E8F0]">
              Default Scroll Speed
            </div>
            <div className="text-[12px] text-[#94A3B8]">
              0.5x – 3.0x in 0.25x steps
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              aria-label="Decrease default scroll speed"
              disabled={settings.scrollSpeed <= MIN_SCROLL_SPEED}
              onClick={() =>
                onChangeScrollSpeed(settings.scrollSpeed - SCROLL_SPEED_STEP)
              }
              className="w-12 h-12 rounded-xl bg-[#131927] border border-white/[0.12] text-[20px] font-bold text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer disabled:opacity-35"
            >
              -
            </button>
            <span
              aria-live="polite"
              className="w-16 text-center text-[15px] font-bold sc-mono tabular-nums text-[#38BDF8]"
            >
              {formatSpeed(settings.scrollSpeed)}
            </span>
            <button
              type="button"
              aria-label="Increase default scroll speed"
              disabled={settings.scrollSpeed >= MAX_SCROLL_SPEED}
              onClick={() =>
                onChangeScrollSpeed(settings.scrollSpeed + SCROLL_SPEED_STEP)
              }
              className="w-12 h-12 rounded-xl bg-[#131927] border border-white/[0.12] text-[20px] font-bold text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer disabled:opacity-35"
            >
              +
            </button>
          </div>
        </div>
      </section>

      {/* Audio / Visual Latency Offset */}
      <section className="rounded-2xl bg-[#0C1019] border border-white/[0.09] p-4 space-y-4">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 className="text-[15px] font-semibold text-[#F8FAFC]">
              Audio Offset
            </h2>
            <p className="text-[13px] text-[#94A3B8] mt-0.5">
              Positive values delay arrows to match Bluetooth audio latency.
            </p>
          </div>
          <span
            aria-live="polite"
            className="shrink-0 px-2.5 py-1 rounded-lg bg-[#131927] border border-white/[0.12] text-[14px] font-semibold sc-mono tabular-nums text-[#38BDF8]"
          >
            {formatSignedOffsetMs(settings.audioOffsetMs)}
          </span>
        </div>

        <input
          type="range"
          min={MIN_AUDIO_OFFSET_MS}
          max={MAX_AUDIO_OFFSET_MS}
          step={5}
          value={settings.audioOffsetMs}
          aria-label="Audio offset in milliseconds"
          onChange={(e) => onChangeOffset(Number(e.target.value))}
          className="w-full"
        />

        <div className="flex items-center justify-between text-[11px] sc-mono tabular-nums text-[#94A3B8]">
          <span>{MIN_AUDIO_OFFSET_MS} ms</span>
          <span>0 ms</span>
          <span>+{MAX_AUDIO_OFFSET_MS} ms</span>
        </div>

        <div className="grid grid-cols-3 gap-2">
          <button
            type="button"
            disabled={settings.audioOffsetMs <= MIN_AUDIO_OFFSET_MS}
            onClick={() => onChangeOffset(settings.audioOffsetMs - 5)}
            className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold sc-mono text-[#E2E8F0] cursor-pointer disabled:opacity-40"
          >
            -5 ms
          </button>
          <button
            type="button"
            disabled={settings.audioOffsetMs === DEFAULT_AUDIO_OFFSET_MS}
            onClick={() => onChangeOffset(DEFAULT_AUDIO_OFFSET_MS)}
            className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-medium text-[#CBD5E1] cursor-pointer disabled:opacity-40"
          >
            Reset
          </button>
          <button
            type="button"
            disabled={settings.audioOffsetMs >= MAX_AUDIO_OFFSET_MS}
            onClick={() => onChangeOffset(settings.audioOffsetMs + 5)}
            className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold sc-mono text-[#E2E8F0] cursor-pointer disabled:opacity-40"
          >
            +5 ms
          </button>
        </div>
      </section>

      {/* Haptics */}
      <section className="rounded-2xl bg-[#0C1019] border border-white/[0.09] p-4 flex items-center justify-between gap-4">
        <div>
          <h2 className="text-[15px] font-semibold text-[#F8FAFC]">
            Pad Haptics
          </h2>
          <p className="text-[13px] text-[#94A3B8] mt-0.5">
            Light tap vibration while playing arrows.
          </p>
        </div>
        <button
          type="button"
          role="switch"
          aria-checked={settings.hapticsEnabled}
          aria-label="Toggle pad haptics"
          onClick={() => onToggleHaptics(!settings.hapticsEnabled)}
          className={`relative w-14 min-h-[44px] inline-flex items-center shrink-0 cursor-pointer`}
        >
          <span
            className={`w-12 h-7 rounded-full border transition flex items-center px-0.5 ${
              settings.hapticsEnabled
                ? "bg-[#2563EB] border-[#38BDF8]/60 justify-end"
                : "bg-[#131927] border-white/[0.16] justify-start"
            }`}
          >
            <span className="w-5 h-5 rounded-full bg-[#F8FAFC] shadow" />
          </span>
        </button>
      </section>

      {/* Offline Storage */}
      <section className="rounded-2xl bg-[#0C1019] border border-white/[0.09] p-4 space-y-3">
        <div className="flex items-center justify-between gap-3">
          <div>
            <h2 className="text-[15px] font-semibold text-[#F8FAFC]">
              Offline Storage
            </h2>
            <p className="text-[13px] text-[#94A3B8] mt-0.5 sc-mono tabular-nums">
              {userSongCount} saved song{userSongCount === 1 ? "" : "s"} ({formatBytes(storageBytes)})
            </p>
          </div>
          <button
            type="button"
            disabled={clearingCache}
            onClick={onClearCache}
            className="min-h-[44px] px-3.5 rounded-xl bg-[#131927] border border-white/[0.12] text-[13px] font-medium text-[#E2E8F0] cursor-pointer disabled:opacity-50"
          >
            {clearingCache ? "Clearing..." : "Clear Cache"}
          </button>
        </div>
        <p className="text-[12px] text-[#94A3B8]">
          Clearing cache only removes temporary export files. Your saved songs and starter tracks remain offline.
        </p>
      </section>

      {/* Free Quota & Privacy */}
      <section className="rounded-2xl bg-[#0C1019] border border-white/[0.09] p-4 space-y-3 text-[13px] text-[#94A3B8]">
        <div>
          <h2 className="text-[15px] font-semibold text-[#F8FAFC]">
            Daily Free Quota
          </h2>
          <p className="mt-0.5 leading-relaxed">
            New chart generation uses a shared daily free cloud quota. Playing starter tracks, saved charts, and exporting .sm ZIP folders are always free and offline.
          </p>
        </div>

        <div className="pt-2 border-t border-white/[0.08] flex items-center justify-between gap-3">
          <a
            href="https://stepcov.net/privacy"
            target="_blank"
            rel="noopener noreferrer"
            className="min-h-[44px] inline-flex items-center text-[14px] font-medium text-[#7DD3FC] underline decoration-[#38BDF8]/40 underline-offset-4"
          >
            Privacy Policy
          </a>
          <span className="text-[12px] sc-mono text-[#94A3B8]">
            StepCOVNet Mobile
          </span>
        </div>
      </section>
    </div>
  );
}
