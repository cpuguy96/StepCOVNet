import { Suspense, useEffect, useRef, useState } from "react";
import { formatSignedOffsetMs, formatSpeed } from "@chart/chartConstants";
import {
  ChunkErrorBoundary,
  OverlayLoadingFallback,
  createRetryableLazy,
} from "../components/ChunkErrorBoundary";
import { formatBytes } from "../services/audioValidate";
import { BACK_PRIORITY } from "../services/backNavigation";
import {
  MAX_SCROLL_SPEED,
  MIN_SCROLL_SPEED,
  SCROLL_SPEED_STEP,
} from "../services/settingsStore";
import type { AppSettings, ScrollDirection } from "../types/song";

const lazyAudioSyncModal = createRetryableLazy(() =>
  import("../components/AudioSyncModal").then((m) => ({
    default: m.AudioSyncModal,
  })),
);
const AudioSyncModalComp = lazyAudioSyncModal.Component;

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
  onOpenAudioSync?: () => void;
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
  onOpenAudioSync,
}: SettingsScreenProps) {
  const [calibratorOpen, setCalibratorOpen] = useState(false);
  const standaloneModalOpen = !onOpenAudioSync && calibratorOpen;
  const calibrateBtnRef = useRef<HTMLButtonElement | null>(null);
  const prevStandaloneOpenRef = useRef(false);

  useEffect(() => {
    if (onOpenAudioSync && calibratorOpen) {
      setCalibratorOpen(false);
    }
  }, [onOpenAudioSync, calibratorOpen]);

  useEffect(() => {
    const wasOpen = prevStandaloneOpenRef.current;
    prevStandaloneOpenRef.current = standaloneModalOpen;
    if (wasOpen && !standaloneModalOpen) {
      const active =
        typeof document !== "undefined" ? document.activeElement : null;
      if (
        !active ||
        active === document.body ||
        active === document.documentElement
      ) {
        const btn = calibrateBtnRef.current;
        if (btn && btn.closest("[inert]") === null) {
          btn.focus({ preventScroll: true });
        }
      }
    }
  }, [standaloneModalOpen]);

  const preloadAudioSync = () => {
    if (onOpenAudioSync) return;
    void lazyAudioSyncModal.load().catch(() => {});
  };

  return (
    <div className="px-4 pt-3 pb-8 [@media(min-height:451px)_and_(max-height:600px)]:pt-2 [@media(min-height:451px)_and_(max-height:600px)]:pb-6 [@media(max-height:450px)]:pt-1.5 [@media(max-height:450px)]:pb-4 max-w-lg mx-auto">
      <div
        aria-hidden={standaloneModalOpen ? "true" : undefined}
        inert={standaloneModalOpen}
      >
      <header className="pt-1 pb-4 [@media(min-height:451px)_and_(max-height:600px)]:pb-2.5 [@media(max-height:450px)]:pt-0 [@media(max-height:450px)]:pb-1.5">
        <h1 className="text-[22px] [@media(max-height:450px)]:text-[19px] font-semibold tracking-tight text-[#F8FAFC] leading-tight">
          Settings
        </h1>
      </header>

      {/* Frameless Gameplay section */}
      <section aria-label="Gameplay settings" className="py-4 [@media(min-height:451px)_and_(max-height:600px)]:py-2.5 [@media(max-height:450px)]:py-2 border-t border-white/[0.08] space-y-4 [@media(min-height:451px)_and_(max-height:600px)]:space-y-2.5 [@media(max-height:450px)]:space-y-1.5">
        <h2 className="text-[14px] font-semibold text-[#F8FAFC]">
          Gameplay
        </h2>

        <div className="flex items-center justify-between gap-3">
          <span className="text-[14px] font-medium text-[#E2E8F0]">
            Direction
          </span>
          <div
            role="group"
            aria-label="Scroll direction"
            className="w-[164px] min-[360px]:w-[180px] shrink-0 grid grid-cols-2 p-0.5 rounded-xl bg-[#0B0F17] border border-white/[0.1]"
          >
            {(["down", "up"] as const).map((dir) => {
              const active = settings.scrollDirection === dir;
              return (
                <button
                  key={dir}
                  type="button"
                  aria-pressed={active}
                  onClick={() => onChangeScrollDirection(dir)}
                  className={`min-h-[44px] rounded-[10px] text-[13px] font-semibold border transition cursor-pointer inline-flex items-center justify-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10 ${
                    active
                      ? "bg-[#1E293B] border-white/[0.16] text-[#F8FAFC]"
                      : "bg-transparent border-transparent text-[#94A3B8] hover:text-[#CBD5E1]"
                  }`}
                >
                  <span aria-hidden="true">{dir === "down" ? "↓" : "↑"}</span>
                  <span>{dir === "down" ? "Down" : "Up"}</span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="flex items-center justify-between gap-3">
          <span className="text-[14px] font-medium text-[#E2E8F0]">
            Scroll Speed
          </span>
          <div
            role="group"
            aria-label="Scroll speed"
            className="w-[164px] min-[360px]:w-[180px] shrink-0 grid grid-cols-[44px_1fr_44px] items-center rounded-xl border border-white/[0.1] bg-[#0B0F17] overflow-hidden"
          >
            <button
              type="button"
              aria-label="Decrease scroll speed"
              disabled={settings.scrollSpeed <= MIN_SCROLL_SPEED}
              onClick={() =>
                onChangeScrollSpeed(settings.scrollSpeed - SCROLL_SPEED_STEP)
              }
              className="h-11 rounded-l-xl inline-flex items-center justify-center text-[18px] font-semibold text-[#F8FAFC] hover:bg-white/[0.06] cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
            >
              −
            </button>
            <span
              role="status"
              aria-live="polite"
              aria-atomic="true"
              className="text-center text-[14px] font-semibold sc-mono tabular-nums text-[#F8FAFC]"
            >
              {formatSpeed(settings.scrollSpeed)}
            </span>
            <button
              type="button"
              aria-label="Increase scroll speed"
              disabled={settings.scrollSpeed >= MAX_SCROLL_SPEED}
              onClick={() =>
                onChangeScrollSpeed(settings.scrollSpeed + SCROLL_SPEED_STEP)
              }
              className="h-11 rounded-r-xl inline-flex items-center justify-center text-[18px] font-semibold text-[#F8FAFC] hover:bg-white/[0.06] cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
            >
              +
            </button>
          </div>
        </div>

        <div className="flex items-center justify-between gap-4">
          <span className="text-[14px] font-medium text-[#E2E8F0]">
            Vibration
          </span>
          <button
            type="button"
            role="switch"
            aria-checked={settings.hapticsEnabled}
            aria-label="Toggle vibration"
            onClick={() => onToggleHaptics(!settings.hapticsEnabled)}
            className="relative w-14 min-h-[44px] rounded-xl inline-flex items-center justify-end shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <span
              aria-hidden="true"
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

      {/* Frameless Audio Sync row -> opens Tap-to-Sync modal */}
      <section aria-label="Audio sync" className="py-4 [@media(min-height:451px)_and_(max-height:600px)]:py-2.5 [@media(max-height:450px)]:py-2 border-t border-white/[0.08]">
        <div className="flex items-center justify-between gap-3">
          <div>
            <h2 className="text-[14px] font-semibold text-[#F8FAFC]">
              Audio Sync
            </h2>
            <p
              role="status"
              aria-live="polite"
              aria-atomic="true"
              className="text-[13px] sc-mono tabular-nums text-[#94A3B8] mt-0.5"
            >
              {formatSignedOffsetMs(settings.audioOffsetMs)}
            </p>
          </div>
          <button
            ref={calibrateBtnRef}
            type="button"
            onMouseEnter={preloadAudioSync}
            onFocus={preloadAudioSync}
            onTouchStart={preloadAudioSync}
            onClick={() => {
              if (onOpenAudioSync) {
                onOpenAudioSync();
              } else {
                setCalibratorOpen(true);
              }
            }}
            className="min-h-[44px] px-4 rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold text-[#F8FAFC] active:bg-white/[0.08] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            Calibrate
          </button>
        </div>
      </section>

      {/* Frameless Storage section */}
      <section aria-label="Storage" className="py-4 [@media(min-height:451px)_and_(max-height:600px)]:py-2.5 [@media(max-height:450px)]:py-2 border-t border-white/[0.08]">
        <div className="flex items-center justify-between gap-3">
          <div className="min-w-0">
            <h2 className="text-[14px] font-semibold text-[#F8FAFC]">
              Storage
            </h2>
            <p className="text-[13px] text-[#94A3B8] mt-0.5 sc-mono tabular-nums">
              {`${userSongCount} saved ${userSongCount === 1 ? "song" : "songs"} (${formatBytes(storageBytes)})`}
            </p>
          </div>
          <button
            type="button"
            disabled={clearingCache}
            aria-busy={clearingCache || undefined}
            onClick={onClearCache}
            className="min-h-[44px] shrink-0 px-3.5 rounded-xl bg-[#131927] border border-white/[0.12] text-[13px] font-medium text-[#E2E8F0] active:bg-white/[0.08] cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            {clearingCache ? "Clearing…" : "Clear Cache"}
          </button>
        </div>
      </section>

      {/* Quiet footer row */}
      <footer className="py-4 [@media(min-height:451px)_and_(max-height:600px)]:py-2.5 [@media(max-height:450px)]:py-2 border-t border-white/[0.08] flex items-center justify-between gap-3">
        <a
          href="https://stepcov.net/privacy"
          target="_blank"
          rel="noopener noreferrer"
          className="min-h-[44px] px-2 -mx-2 rounded-lg inline-flex items-center text-[14px] font-medium text-[#7DD3FC] underline decoration-[#38BDF8]/40 underline-offset-4 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          Privacy Policy
        </a>
        <span className="text-[12px] sc-mono text-[#94A3B8]">
          StepCOVNet
        </span>
      </footer>
      </div>

      {standaloneModalOpen && (
        <ChunkErrorBoundary
          resetKey="settings-audio-sync"
          backPriority={BACK_PRIORITY.MODAL}
          dismissLabel="Close"
          onRetry={() => lazyAudioSyncModal.reset()}
          onDismiss={() => setCalibratorOpen(false)}
        >
          <Suspense
            fallback={
              <OverlayLoadingFallback
                label="Loading audio sync"
                backPriority={BACK_PRIORITY.MODAL}
                onCancel={() => setCalibratorOpen(false)}
              />
            }
          >
            <AudioSyncModalComp
              currentOffsetMs={settings.audioOffsetMs}
              hapticsEnabled={settings.hapticsEnabled}
              onSave={(nextMs) => {
                onChangeOffset(nextMs);
                setCalibratorOpen(false);
              }}
              onClose={() => setCalibratorOpen(false)}
            />
          </Suspense>
        </ChunkErrorBoundary>
      )}
    </div>
  );
}
