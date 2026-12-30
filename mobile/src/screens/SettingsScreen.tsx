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
    <div className="px-4 pt-3 pb-6 max-w-lg mx-auto space-y-4">
      <header className="pt-1">
        <h1 className="text-[22px] font-semibold tracking-tight text-[#F8FAFC] leading-tight">
          Settings
        </h1>
        <p className="text-[13px] text-[#94A3B8] mt-1">
          Gameplay defaults, timing calibration, and offline storage.
        </p>
      </header>

      {/* Gameplay Preferences */}
      <section
        aria-label="Gameplay settings"
        className="rounded-2xl bg-[#0B0F17] border border-white/[0.08] p-4 space-y-4"
      >
        <div>
          <h2 className="text-[15px] font-semibold text-[#F8FAFC]">
            Gameplay
          </h2>
          <p className="text-[13px] text-[#94A3B8] mt-0.5">
            Downscroll drops arrows straight into bottom receptors under your thumbs.
          </p>
        </div>

        <div className="grid grid-cols-2 gap-1 p-1 rounded-xl bg-[#070A10] border border-white/[0.08]">
          {(["down", "up"] as const).map((dir) => {
            const active = settings.scrollDirection === dir;
            return (
              <button
                key={dir}
                type="button"
                aria-pressed={active}
                onClick={() => onChangeScrollDirection(dir)}
                className={`min-h-[44px] rounded-lg text-[14px] font-semibold border transition cursor-pointer ${
                  active
                    ? "bg-[#1E293B] border-white/[0.16] text-[#F8FAFC]"
                    : "bg-transparent border-transparent text-[#94A3B8] hover:text-[#CBD5E1]"
                }`}
              >
                {dir === "down" ? "Downscroll" : "Upscroll"}
              </button>
            );
          })}
        </div>

        <div className="flex items-center justify-between gap-3 pt-3 border-t border-white/[0.07]">
          <div>
            <div className="text-[14px] font-medium text-[#E2E8F0]">
              Default Scroll Speed
            </div>
            <div className="text-[12px] text-[#94A3B8] sc-mono tabular-nums">
              0.5x to 3.0x in 0.25x steps
            </div>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              aria-label="Decrease default scroll speed"
              disabled={settings.scrollSpeed <= MIN_SCROLL_SPEED}
              onClick={() =>
                onChangeScrollSpeed(settings.scrollSpeed - SCROLL_SPEED_STEP)
              }
              className="w-11 h-11 rounded-xl bg-[#131927] border border-white/[0.12] text-[20px] font-semibold text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer disabled:opacity-35"
            >
              -
            </button>
            <span
              aria-live="polite"
              className="w-16 text-center text-[15px] font-semibold sc-mono tabular-nums text-[#F8FAFC]"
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
              className="w-11 h-11 rounded-xl bg-[#131927] border border-white/[0.12] text-[20px] font-semibold text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer disabled:opacity-35"
            >
              +
            </button>
          </div>
        </div>

        <div className="flex items-center justify-between gap-4 pt-3 border-t border-white/[0.07]">
          <div>
            <div className="text-[14px] font-medium text-[#E2E8F0]">
              Pad Haptics
            </div>
            <p className="text-[12px] text-[#94A3B8] mt-0.5">
              Light tap vibration while playing arrows.
            </p>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={settings.hapticsEnabled}
            aria-label="Toggle pad haptics"
            onClick={() => onToggleHaptics(!settings.hapticsEnabled)}
            className="relative w-14 min-h-[44px] inline-flex items-center justify-end shrink-0 cursor-pointer"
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
        </div>
      </section>

      {/* Audio / Visual Latency Offset */}
      <section className="rounded-2xl bg-[#0B0F17] border border-white/[0.08] p-4 space-y-4">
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
            className="shrink-0 px-2.5 py-1 rounded-lg bg-[#070A10] border border-white/[0.1] text-[14px] font-semibold sc-mono tabular-nums text-[#F8FAFC]"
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
          className="min-w-0 w-full"
        />

        <div className="flex items-center justify-between text-[12px] sc-mono tabular-nums text-[#94A3B8]">
          <span>{MIN_AUDIO_OFFSET_MS} ms</span>
          <span>0 ms</span>
          <span>+{MAX_AUDIO_OFFSET_MS} ms</span>
        </div>

        <div className="grid grid-cols-3 gap-2">
          <button
            type="button"
            disabled={settings.audioOffsetMs <= MIN_AUDIO_OFFSET_MS}
            onClick={() => onChangeOffset(settings.audioOffsetMs - 5)}
            className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold sc-mono tabular-nums text-[#E2E8F0] cursor-pointer disabled:opacity-40"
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
            className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold sc-mono tabular-nums text-[#E2E8F0] cursor-pointer disabled:opacity-40"
          >
            +5 ms
          </button>
        </div>
      </section>

      {/* Offline Storage */}
      <section className="rounded-2xl bg-[#0B0F17] border border-white/[0.08] p-4 space-y-3">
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
      <section className="rounded-2xl bg-[#0B0F17] border border-white/[0.08] p-4 space-y-3 text-[13px] text-[#94A3B8]">
        <div>
          <h2 className="text-[15px] font-semibold text-[#F8FAFC]">
            Daily Free Quota
          </h2>
          <p className="mt-0.5 leading-relaxed">
            New chart generation uses a shared daily free cloud quota. Playing starter tracks, saved charts, and exporting .sm ZIP folders are always free and offline.
          </p>
        </div>

        <div className="pt-2 border-t border-white/[0.07] flex items-center justify-between gap-3">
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
