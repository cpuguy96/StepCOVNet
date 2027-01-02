import { type RefObject, useEffect } from "react";
import { Capacitor } from "@capacitor/core";
import { KeepAwake } from "@capacitor-community/keep-awake";
import { ScreenOrientation } from "@capacitor/screen-orientation";
import type { DifficultyName } from "@chart/SmParser";
import {
  shouldReleaseAudioOnUnmount,
  type StagePhase,
} from "../screens/playAlongHelpers";

export interface UsePlayAlongEffectsOptions {
  songId: string;
  audioUrl: string;
  jacketUrl?: string;
  backgroundUrl?: string;
  activeDifficulty: DifficultyName;
  autoplay: boolean;
  preUnlockedAudio: HTMLAudioElement | null;
  audioRef: RefObject<HTMLAudioElement | null>;
  ownsAudioRef: RefObject<boolean>;
  bgImageRef: RefObject<HTMLImageElement | null>;
  phaseRef: RefObject<StagePhase>;
  audioUnlockGenRef: RefObject<number>;
  onStartPlaybackRun: (reuseGestureStart?: boolean) => void;
  onFinishRun: () => void;
  onPause: () => void;
  onReleaseAllInputs: (clearVisualGlow?: boolean) => void;
}

/** Side-effect lifecycle hooks for PlayAlongScreen: artwork preload, wake/orientation lock, audio mount/unmount & background pause. */
export function usePlayAlongEffects({
  songId,
  audioUrl,
  jacketUrl,
  backgroundUrl,
  activeDifficulty,
  autoplay,
  preUnlockedAudio,
  audioRef,
  ownsAudioRef,
  bgImageRef,
  phaseRef,
  audioUnlockGenRef,
  onStartPlaybackRun,
  onFinishRun,
  onPause,
  onReleaseAllInputs,
}: UsePlayAlongEffectsOptions): void {
  // Preload optional dimmed song artwork image for Canvas2D backdrop (cancellation-safe)
  useEffect(() => {
    const artUrl = jacketUrl ?? backgroundUrl;
    if (!artUrl || typeof Image === "undefined") {
      bgImageRef.current = null;
      return;
    }
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (!cancelled) {
        bgImageRef.current = img;
      }
    };
    img.onerror = () => {
      if (!cancelled) {
        bgImageRef.current = null;
      }
    };
    img.src = artUrl;
    return () => {
      cancelled = true;
      bgImageRef.current = null;
    };
  }, [backgroundUrl, bgImageRef, jacketUrl]);

  // Lock orientation to portrait & keep screen awake during play
  useEffect(() => {
    if (!Capacitor.isNativePlatform()) return;
    void ScreenOrientation.lock({ orientation: "portrait" }).catch(
      () => undefined,
    );
    void KeepAwake.keepAwake().catch(() => undefined);
    return () => {
      void KeepAwake.allowSleep().catch(() => undefined);
      void ScreenOrientation.unlock().catch(() => undefined);
    };
  }, []);

  // Initialize audio element (reusing pre-unlocked element when provided) and launch run
  useEffect(() => {
    const audio = preUnlockedAudio ?? new Audio();
    const ownedUnlockSeq = audio.dataset.scUnlockSeq;
    ownsAudioRef.current = !preUnlockedAudio;
    audioRef.current = audio;
    audio.setAttribute("playsinline", "true");
    audio.preload = "auto";
    if (audio.dataset.scSrc !== audioUrl) {
      delete audio.dataset.scUnlockState;
      audio.muted = false;
      audio.src = audioUrl;
      audio.dataset.scSrc = audioUrl;
    }

    const onEnded = () => {
      if (phaseRef.current === "playing") {
        onFinishRun();
      }
    };
    audio.addEventListener("ended", onEnded);

    onStartPlaybackRun(true);

    return () => {
      audioUnlockGenRef.current += 1;
      onReleaseAllInputs();
      audio.removeEventListener("ended", onEnded);
      // Preserve a newer sibling launch's synchronous gesture priming on the shared audio element
      if (
        shouldReleaseAudioOnUnmount(
          ownsAudioRef.current,
          audio.dataset.scUnlockSeq,
          ownedUnlockSeq,
        )
      ) {
        delete audio.dataset.scUnlockState;
        audio.muted = false;
        audio.pause();
      }
      if (ownsAudioRef.current) {
        audio.removeAttribute("src");
        audio.load();
      }
      audioRef.current = null;
    };
    // Intentionally tied to song & difficulty launch identity
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [songId, audioUrl, activeDifficulty, autoplay]);

  // Pause automatically if app/tab goes into background; release held inputs on window focus loss
  useEffect(() => {
    const onVisibility = () => {
      if (document.hidden) {
        onPause();
      }
    };
    const onWindowBlur = () => {
      onReleaseAllInputs();
    };
    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("blur", onWindowBlur);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("blur", onWindowBlur);
    };
  }, [onPause, onReleaseAllInputs]);
}
