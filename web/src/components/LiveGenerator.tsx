import { useEffect, useId, useRef, useState } from "react";
import { AudiusSongBrowser, type AudiusTrack } from "./AudiusSongBrowser";
import { UploadComingSoonCard } from "./UploadComingSoonCard";
import {
  base64ToUint8Array,
  buildStepManiaSmFile,
  buildStepManiaZip,
  sanitizeSongName,
} from "./chart/SmPackager";

export type SongSourceTab = "browse" | "upload";

export interface GeneratedChartResult {
  title: string;
  artist?: string;
  smText: string;
  audioUrl: string;
  audioFilename: string;
  audioBlob?: Blob | null;
  bpm: number;
  source?: "upload" | "audius";
  sourceUrl?: string;
  artworkUrl?: string;
  bannerData?: Uint8Array | null;
  backgroundData?: Uint8Array | null;
  jacketData?: Uint8Array | null;
  jacketFilename?: string;
}

export interface LiveGeneratorProps {
  disabled?: boolean;
  /** False while hidden in StudioWidget so active song audio previews stop cleanly. */
  active?: boolean;
  initialSource?: SongSourceTab;
  onGenerated: (
    result: GeneratedChartResult,
    options?: { startPlay?: boolean },
  ) => void;
  onBackToStudio?: () => void;
  onStatusToast?: (msg: string) => void;
  onBusyChange?: (busy: boolean) => void;
  onInteractionNeeded?: () => void;
}

export type UploadPhase = "idle" | "checking" | "verifying" | "generating";

export class UserFacingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "UserFacingError";
  }
}

export function toFriendlyUploadError(err: unknown): string {
  if (err instanceof UserFacingError && err.message.trim().length > 0) {
    return err.message;
  }
  return "Could not make a chart for this song. Please try again.";
}

export function canAcceptUpload(
  busyOrPhase: boolean | UploadPhase,
  inFlight: boolean,
): boolean {
  const isBusy =
    typeof busyOrPhase === "boolean" ? busyOrPhase : busyOrPhase !== "idle";
  return !isBusy && !inFlight;
}

export function isGenerationActive(phase: UploadPhase): boolean {
  return phase === "generating";
}

export function getBusyStatusHint(
  elapsedSec: number,
  phase: UploadPhase = "generating",
  needsVerificationInteraction = false,
): string {
  if (phase === "checking") {
    return "Checking audio format and duration…";
  }
  if (phase === "verifying") {
    return needsVerificationInteraction
      ? "Complete the security check above to start uploading your song."
      : "Completing quick security check before uploading…";
  }
  if (elapsedSec >= 20) {
    return "Still building your chart. First song can take up to 90s.";
  }
  return "Usually takes 15–30s (up to a minute on the first song).";
}

export function getDropzoneUiState(
  busyOrPhase: boolean | UploadPhase,
  needsVerificationInteraction = false,
): {
  ariaDisabled: boolean;
  tabIndex: number;
  headline: string;
  subtext: string;
  ctaLabel: string;
} {
  const phase: UploadPhase =
    typeof busyOrPhase === "boolean"
      ? busyOrPhase
        ? "generating"
        : "idle"
      : busyOrPhase;

  if (phase === "checking") {
    return {
      ariaDisabled: true,
      tabIndex: -1,
      headline: "Checking your audio…",
      subtext: "Cancel below if you want to pick a different song.",
      ctaLabel: "Checking…",
    };
  }
  if (phase === "verifying") {
    if (needsVerificationInteraction) {
      return {
        ariaDisabled: true,
        tabIndex: -1,
        headline: "Verification needed to upload",
        subtext:
          "Approve the security check above to start generating, or cancel below.",
        ctaLabel: "Waiting for verification…",
      };
    }
    return {
      ariaDisabled: true,
      tabIndex: -1,
      headline: "Verifying before upload…",
      subtext:
        "Completing a quick security check before starting. Cancel below to pick a different song.",
      ctaLabel: "Verifying…",
    };
  }
  if (phase === "generating") {
    return {
      ariaDisabled: true,
      tabIndex: -1,
      headline: "Generating your chart…",
      subtext: "Cancel below if you want to pick a different song.",
      ctaLabel: "Generating…",
    };
  }
  return {
    ariaDisabled: false,
    tabIndex: 0,
    headline: "Drop your song here",
    subtext: "MP3, WAV, OGG, FLAC, or M4A, up to 6 minutes. We never save your audio.",
    ctaLabel: "Choose Audio File",
  };
}

const MAX_BYTES = 25 * 1024 * 1024;
const MAX_DURATION_SEC = 360;
const MAX_POLL_ATTEMPTS = 90;
const MAX_TRANSIENT_POLL_ERRORS = 3;
const ALLOWED_EXT_RE = /\.(?:mp3|wav|ogg|flac|m4a)$/i;
const TURNSTILE_SITE_KEY =
  (import.meta.env.PUBLIC_TURNSTILE_SITE_KEY as string | undefined)?.trim() ||
  "";

declare global {
  interface Window {
    turnstile?: {
      render: (
        container: HTMLElement,
        options: {
          sitekey: string;
          action?: string;
          theme?: "light" | "dark" | "auto";
          appearance?: "always" | "execute" | "interaction-only";
          execution?: "render" | "execute";
          size?: "normal" | "flexible" | "compact";
          callback?: (token: string) => void;
          "before-interactive-callback"?: () => void;
          "after-interactive-callback"?: () => void;
          "error-callback"?: () => void;
          "expired-callback"?: () => void;
          "timeout-callback"?: () => void;
        },
      ) => string;
      execute: (widgetId: string) => void;
      reset: (widgetId: string) => void;
      remove: (widgetId: string) => void;
    };
  }
}

type StageStatus = "idle" | "queued" | "running" | "done" | "error";

const STAGE_LABELS = [
  "1. Tempo & Beats",
  "2. Step Timing",
  "3. 4-Panel Footwork",
  "4. Ready to Play",
] as const;

async function probeAudioDuration(file: File): Promise<number> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const audio = new Audio();
    const cleanup = () => URL.revokeObjectURL(url);
    audio.onloadedmetadata = () => {
      const dur = Number.isFinite(audio.duration) ? audio.duration : 0;
      cleanup();
      resolve(dur);
    };
    audio.onerror = () => {
      cleanup();
      resolve(0);
    };
    audio.src = url;
  });
}

function loadTurnstileScript(): Promise<void> {
  if (typeof window === "undefined" || window.turnstile) {
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    const existing = document.querySelector<HTMLScriptElement>(
      'script[data-stepcovnet-turnstile="1"]',
    );
    if (existing) {
      existing.addEventListener("load", () => resolve(), { once: true });
      existing.addEventListener(
        "error",
        () =>
          reject(
            new UserFacingError("Could not load the security check. Please try again."),
          ),
        { once: true },
      );
      return;
    }
    const script = document.createElement("script");
    script.src =
      "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
    script.async = true;
    script.defer = true;
    script.dataset.stepcovnetTurnstile = "1";
    script.onload = () => resolve();
    script.onerror = () => {
      script.remove();
      reject(
        new UserFacingError("Could not load the security check. Please try again."),
      );
    };
    document.head.appendChild(script);
  });
}

export default function LiveGenerator({
  disabled = false,
  active = true,
  initialSource = "browse",
  onGenerated,
  onBackToStudio,
  onStatusToast,
  onBusyChange,
  onInteractionNeeded,
}: LiveGeneratorProps) {
  const [sourceTab, setSourceTab] = useState<SongSourceTab>(initialSource);
  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [activeSongLabel, setActiveSongLabel] = useState<string | null>(null);
  const [activeAudiusTrackId, setActiveAudiusTrackId] = useState<string | null>(
    null,
  );
  const [stages, setStages] = useState<StageStatus[]>([
    "idle",
    "idle",
    "idle",
    "idle",
  ]);
  const [statusLabel, setStatusLabel] = useState("Ready");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [phase, setPhase] = useState<UploadPhase>("idle");
  const [needsVerificationInteraction, setNeedsVerificationInteraction] =
    useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [readyResult, setReadyResult] = useState<GeneratedChartResult | null>(
    null,
  );
  const inputRef = useRef<HTMLInputElement | null>(null);
  const browseTabRef = useRef<HTMLButtonElement | null>(null);
  const uploadTabRef = useRef<HTMLButtonElement | null>(null);
  const turnstileRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const inFlightRef = useRef(false);
  const tabIdPrefix = useId();

  const busy = phase !== "idle";
  const generating = isGenerationActive(phase);

  useEffect(() => {
    onBusyChange?.(generating);
  }, [generating, onBusyChange]);

  useEffect(() => {
    if (!generating) {
      setElapsedSec(0);
      return;
    }
    const started = Date.now();
    setElapsedSec(0);
    const id = window.setInterval(() => {
      setElapsedSec(Math.max(0, Math.floor((Date.now() - started) / 1000)));
    }, 1000);
    return () => window.clearInterval(id);
  }, [generating]);

  // Abort active polling on unmount
  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      abortRef.current = null;
      inFlightRef.current = false;
    };
  }, []);

  if (disabled) {
    return <UploadComingSoonCard onBackToStudio={onBackToStudio} />;
  }

  const obtainTurnstileToken = async (signal: AbortSignal): Promise<string> => {
    if (!TURNSTILE_SITE_KEY) {
      throw new UserFacingError(
        "Browser song upload isn't available on this page right now. Try the free offline app instead.",
      );
    }
    if (!turnstileRef.current) {
      throw new UserFacingError(
        "Could not start the security check. Please try again.",
      );
    }
    await loadTurnstileScript();
    if (signal.aborted) return "";
    if (!window.turnstile || !turnstileRef.current) {
      throw new UserFacingError(
        "Could not load the security check. Please try again.",
      );
    }

    return new Promise((resolve, reject) => {
      const container = turnstileRef.current!;
      let settled = false;
      let widgetId = "";
      const cleanup = () => {
        signal.removeEventListener("abort", onAbort);
        setNeedsVerificationInteraction(false);
        if (widgetId) {
          const idToRemove = widgetId;
          widgetId = "";
          try {
            window.turnstile?.remove(idToRemove);
          } catch {
            // ignore widget cleanup errors
          }
        }
      };
      const onAbort = () => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve("");
      };
      signal.addEventListener("abort", onAbort, { once: true });

      const settleResolve = (token: string) => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(token);
      };
      const settleReject = (err: Error) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(err);
      };

      try {
        const size =
          typeof window !== "undefined" && window.innerWidth < 360
            ? "compact"
            : "normal";
        const renderedId = window.turnstile!.render(container, {
          sitekey: TURNSTILE_SITE_KEY,
          action: "generate_chart",
          theme: "dark",
          size,
          appearance: "interaction-only",
          execution: "execute",
          callback: (token: string) => settleResolve(token),
          "before-interactive-callback": () => {
            if (settled || signal.aborted) return;
            setNeedsVerificationInteraction(true);
            setStatusLabel("Verification required");
            onInteractionNeeded?.();
            onStatusToast?.("Complete the security check to start uploading.");
          },
          "after-interactive-callback": () => {
            if (settled || signal.aborted) return;
            setNeedsVerificationInteraction(false);
            setStatusLabel("Verifying…");
          },
          "error-callback": () =>
            settleReject(
              new UserFacingError("Security check failed. Please try again."),
            ),
          "expired-callback": () =>
            settleReject(
              new UserFacingError("Verification expired. Please try again."),
            ),
          "timeout-callback": () =>
            settleReject(
              new UserFacingError("Verification timed out. Please try again."),
            ),
        });
        widgetId = renderedId;
        if (settled) {
          cleanup();
          return;
        }
        window.turnstile!.execute(widgetId);
      } catch {
        settleReject(
          new UserFacingError("Security check failed. Please try again."),
        );
      }
    });
  };

  const resetProgress = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    inFlightRef.current = false;
    setSelectedFile(null);
    setActiveSongLabel(null);
    setActiveAudiusTrackId(null);
    setPhase("idle");
    setNeedsVerificationInteraction(false);
    setElapsedSec(0);
    setDragActive(false);
    setStages(["idle", "idle", "idle", "idle"]);
    setStatusLabel("Ready");
    setErrorMsg(null);
    setReadyResult(null);
  };

  const applyStageIndex = (activeIdx: number, allDone = false) => {
    setStages(
      STAGE_LABELS.map((_, idx) => {
        if (allDone) return "done";
        if (idx < activeIdx) return "done";
        if (idx === activeIdx) return "running";
        return "queued";
      }),
    );
  };

  interface CompletedPollPayload {
    status: "queued" | "running" | "completed" | "failed";
    stage?: number;
    error?: string;
    sm_text?: string;
    title?: string;
    bpm?: number;
    banner_b64?: string | null;
    background_b64?: string | null;
    jacket_b64?: string | null;
    jacket_filename?: string | null;
  }

  const pollJobUntilComplete = async (
    jobId: string,
    cached: boolean,
    startedAt: number,
    signal: AbortSignal,
  ): Promise<CompletedPollPayload | null> => {
    let transientErrors = 0;
    setStatusLabel(cached ? "Loading cached chart…" : "Generating…");
    applyStageIndex(cached ? 2 : 0);

    for (let attempt = 0; attempt < MAX_POLL_ATTEMPTS; attempt++) {
      if (signal.aborted) return null;
      if (!(cached && attempt === 0)) {
        await new Promise((r) => setTimeout(r, 2000));
      }
      if (signal.aborted) return null;

      let pollRes: Response;
      try {
        pollRes = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
          signal,
        });
      } catch {
        if (signal.aborted) return null;
        transientErrors += 1;
        if (transientErrors >= MAX_TRANSIENT_POLL_ERRORS) {
          throw new UserFacingError(
            "Lost connection while checking your chart. Check your internet and try again.",
          );
        }
        continue;
      }

      if (!pollRes.ok) {
        if (
          pollRes.status >= 500 &&
          transientErrors < MAX_TRANSIENT_POLL_ERRORS
        ) {
          transientErrors += 1;
          continue;
        }
        const body = (await pollRes.json().catch(() => ({}))) as {
          error?: string;
          detail?: string;
        };
        throw new UserFacingError(
          body.error ||
            body.detail ||
            "Could not check chart progress right now. Please try again.",
        );
      }

      transientErrors = 0;
      const poll = (await pollRes.json().catch(() => null)) as CompletedPollPayload | null;
      if (signal.aborted) return null;
      if (!poll) {
        throw new UserFacingError(
          "Could not check chart progress right now. Please try again.",
        );
      }

      if (poll.status === "failed") {
        throw new UserFacingError(
          poll.error || "Could not make a chart for this song. Please try again.",
        );
      }
      if (poll.status === "completed" && poll.sm_text) {
        return poll;
      }
      const elapsedNowSec = (performance.now() - startedAt) / 1000;
      const nextStage =
        elapsedNowSec >= 25 ? 2 : elapsedNowSec >= 10 ? 1 : 0;
      applyStageIndex(nextStage);
    }

    throw new UserFacingError(
      "This took longer than expected. Try again, or use the free offline app.",
    );
  };

  const finishAudiusTrack = (
    track: AudiusTrack,
    poll: { sm_text: string; title?: string; bpm?: number },
    startedAt: number,
  ) => {
    applyStageIndex(3, true);
    const elapsed = ((performance.now() - startedAt) / 1000).toFixed(1);
    setStatusLabel(`Complete · ${elapsed}s`);
    const safeAudioSlug = sanitizeSongName(track.title, "audius_song");
    const result: GeneratedChartResult = {
      title: poll.title || track.title,
      artist: track.artist,
      smText: poll.sm_text,
      audioUrl: track.stream_url,
      audioFilename: `${safeAudioSlug}.mp3`,
      audioBlob: null,
      bpm: poll.bpm ?? track.bpm ?? 128,
      source: "audius",
      sourceUrl: track.permalink_url,
      artworkUrl: track.artwork_url ?? undefined,
    };
    setErrorMsg(null);
    setReadyResult(result);
    onStatusToast?.("Song is ready to play.");
    onGenerated(result, { startPlay: true });
  };

  const submitAudiusTrack = async (track: AudiusTrack) => {
    if (!canAcceptUpload(busy, inFlightRef.current)) return;

    inFlightRef.current = true;
    setDragActive(false);
    setErrorMsg(null);
    setReadyResult(null);
    setSelectedFile(null);
    setActiveAudiusTrackId(track.id);
    setActiveSongLabel(
      track.artist ? `${track.title} - ${track.artist}` : track.title,
    );
    setPhase("checking");
    setNeedsVerificationInteraction(false);
    setStatusLabel("Checking chart…");
    setStages(["idle", "idle", "idle", "idle"]);

    const controller = new AbortController();
    abortRef.current = controller;
    const startedAt = performance.now();

    try {
      // Fast instant-play cache check before running verification or GPU work
      let cacheRes: Response | null = null;
      try {
        cacheRes = await fetch(
          `/api/audius/chart/${encodeURIComponent(track.id)}?title=${encodeURIComponent(track.title)}`,
          { signal: controller.signal },
        );
      } catch {
        if (controller.signal.aborted) return;
        cacheRes = null;
      }

      if (controller.signal.aborted) return;
      if (cacheRes) {
        if (cacheRes.ok) {
          const cachedPayload = (await cacheRes.json().catch(() => null)) as {
            status?: string;
            sm_text?: string;
            title?: string;
            bpm?: number;
          } | null;
          if (
            cachedPayload?.status === "completed" &&
            typeof cachedPayload.sm_text === "string" &&
            cachedPayload.sm_text.trim().length > 0
          ) {
            finishAudiusTrack(
              track,
              {
                sm_text: cachedPayload.sm_text,
                title: cachedPayload.title,
                bpm: cachedPayload.bpm,
              },
              startedAt,
            );
            return;
          }
        } else if (cacheRes.status === 429) {
          const body = (await cacheRes.json().catch(() => ({}))) as {
            error?: string;
          };
          throw new UserFacingError(
            body.error || "Too many requests right now. Please slow down.",
          );
        }
      }

      setPhase("verifying");
      setStatusLabel("Verifying…");
      const turnstileToken = await obtainTurnstileToken(controller.signal);
      if (controller.signal.aborted) return;
      if (!turnstileToken) {
        throw new UserFacingError("Security check didn't finish. Please try again.");
      }

      const genStartedAt = performance.now();
      setPhase("generating");
      setStatusLabel("Loading audio…");
      setStages(["queued", "queued", "queued", "queued"]);

      let createRes: Response;
      try {
        createRes = await fetch("/api/audius/jobs", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Turnstile-Token": turnstileToken,
          },
          body: JSON.stringify({
            track_id: track.id,
            title: track.title,
          }),
          signal: controller.signal,
        });
      } catch {
        if (controller.signal.aborted) return;
        throw new UserFacingError(
          "Could not reach stepcov.net. Check your connection and try again.",
        );
      }

      if (!createRes.ok) {
        const body = (await createRes.json().catch(() => ({}))) as {
          error?: string;
          detail?: string;
        };
        const apiMessage = body.error || body.detail;
        if (createRes.status === 429) {
          throw new UserFacingError(
            apiMessage ||
              "Hourly limit reached. Download the free offline app or use Google Colab for unlimited songs.",
          );
        }
        if (createRes.status === 503 || createRes.status === 404) {
          throw new UserFacingError(
            apiMessage ||
              "Chart creation isn't available right now. Try a sample song or the free offline app.",
          );
        }
        throw new UserFacingError(
          apiMessage || "Could not load this song right now. Please try again.",
        );
      }

      const createPayload = (await createRes.json().catch(() => null)) as {
        status?: string;
        sm_text?: string;
        title?: string;
        bpm?: number;
        job_id?: string;
        cached?: boolean;
      } | null;

      if (
        createPayload?.status === "completed" &&
        typeof createPayload.sm_text === "string" &&
        createPayload.sm_text.trim().length > 0
      ) {
        finishAudiusTrack(
          track,
          {
            sm_text: createPayload.sm_text,
            title: createPayload.title,
            bpm: createPayload.bpm,
          },
          genStartedAt,
        );
        return;
      }

      const jobId = createPayload?.job_id;
      const cached = Boolean(createPayload?.cached);
      if (!jobId) {
        throw new UserFacingError(
          "Could not start making your chart. Please try again.",
        );
      }

      const poll = await pollJobUntilComplete(
        jobId,
        cached,
        genStartedAt,
        controller.signal,
      );
      if (!poll || !poll.sm_text) return;

      finishAudiusTrack(
        track,
        {
          sm_text: poll.sm_text,
          title: poll.title,
          bpm: poll.bpm,
        },
        genStartedAt,
      );
    } catch (err) {
      if (controller.signal.aborted) return;
      setStatusLabel("Unavailable");
      setStages(["idle", "idle", "idle", "idle"]);
      setErrorMsg(toFriendlyUploadError(err));
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        inFlightRef.current = false;
        setActiveAudiusTrackId(null);
        setNeedsVerificationInteraction(false);
        setPhase("idle");
      }
    }
  };

  const submitFile = async (file: File) => {
    if (!canAcceptUpload(busy, inFlightRef.current)) return;
    if (!ALLOWED_EXT_RE.test(file.name)) {
      setErrorMsg("Choose an MP3, WAV, OGG, FLAC, or M4A song.");
      return;
    }
    if (file.size > MAX_BYTES) {
      setErrorMsg(
        "This song is over 25 MB. Choose a smaller file or use the free offline app.",
      );
      return;
    }

    inFlightRef.current = true;
    setDragActive(false);
    setErrorMsg(null);
    setReadyResult(null);
    setActiveAudiusTrackId(null);
    setSelectedFile(file);
    setActiveSongLabel(file.name);
    setPhase("checking");
    setNeedsVerificationInteraction(false);
    setStatusLabel("Checking audio…");
    setStages(["idle", "idle", "idle", "idle"]);

    const controller = new AbortController();
    abortRef.current = controller;

    const cleanTitle = file.name.replace(/\.[^.]+$/, "");

    try {
      const dur = await probeAudioDuration(file);
      if (controller.signal.aborted) return;
      if (dur > MAX_DURATION_SEC) {
        setSelectedFile(null);
        setActiveSongLabel(null);
        setStages(["idle", "idle", "idle", "idle"]);
        setStatusLabel("Ready");
        setErrorMsg(
          "Choose a song that's 6 minutes or shorter, or use the free offline app.",
        );
        return;
      }

      setPhase("verifying");
      setStatusLabel("Verifying…");
      const turnstileToken = await obtainTurnstileToken(controller.signal);
      if (controller.signal.aborted) return;
      if (!turnstileToken) {
        throw new UserFacingError("Security check didn't finish. Please try again.");
      }

      const startedAt = performance.now();
      setPhase("generating");
      setStatusLabel("Uploading…");
      setStages(["queued", "queued", "queued", "queued"]);

      const headers: Record<string, string> = {
        "Content-Type": file.type || "application/octet-stream",
        "X-Audio-Filename": encodeURIComponent(file.name),
        "X-Song-Title": encodeURIComponent(cleanTitle),
      };
      if (turnstileToken) {
        headers["X-Turnstile-Token"] = turnstileToken;
      }

      let createRes: Response;
      try {
        createRes = await fetch("/api/jobs", {
          method: "POST",
          headers,
          body: file,
          signal: controller.signal,
        });
      } catch {
        if (controller.signal.aborted) return;
        throw new UserFacingError(
          "Could not reach stepcov.net. Check your connection and try again.",
        );
      }

      if (!createRes.ok) {
        const body = (await createRes.json().catch(() => ({}))) as {
          error?: string;
          detail?: string;
        };
        const apiMessage = body.error || body.detail;
        if (createRes.status === 429) {
          throw new UserFacingError(
            apiMessage ||
              "Hourly limit reached. Download the free offline app or use Google Colab for unlimited songs.",
          );
        }
        if (createRes.status === 503 || createRes.status === 404) {
          throw new UserFacingError(
            apiMessage ||
              "Chart creation isn't available right now. Try a sample song or the free offline app.",
          );
        }
        throw new UserFacingError(
          apiMessage || "Could not upload your song right now. Please try again.",
        );
      }

      const createPayload = (await createRes.json().catch(() => null)) as {
        job_id?: string;
        cached?: boolean;
      } | null;
      const jobId = createPayload?.job_id;
      const cached = Boolean(createPayload?.cached);
      if (!jobId) {
        throw new UserFacingError(
          "Could not start making your chart. Please try again.",
        );
      }

      const poll = await pollJobUntilComplete(
        jobId,
        cached,
        startedAt,
        controller.signal,
      );
      if (!poll || !poll.sm_text) return;

      applyStageIndex(3, true);
      const elapsed = ((performance.now() - startedAt) / 1000).toFixed(1);
      setStatusLabel(`Complete · ${elapsed}s`);
      const result: GeneratedChartResult = {
        title: poll.title || cleanTitle,
        smText: poll.sm_text,
        // StudioWidget owns blob: URL creation/revocation from audioBlob so
        // re-playing after switching to sample tracks never hits a revoked URL.
        audioUrl: "",
        audioFilename: file.name,
        audioBlob: file,
        bpm: poll.bpm ?? 128,
        source: "upload",
        bannerData: poll.banner_b64
          ? base64ToUint8Array(poll.banner_b64)
          : null,
        backgroundData: poll.background_b64
          ? base64ToUint8Array(poll.background_b64)
          : null,
        jacketData: poll.jacket_b64
          ? base64ToUint8Array(poll.jacket_b64)
          : null,
        jacketFilename: poll.jacket_filename || undefined,
      };
      setErrorMsg(null);
      setReadyResult(result);
      onStatusToast?.("Your song is ready to play.");
      onGenerated(result, { startPlay: true });
    } catch (err) {
      if (controller.signal.aborted) return;
      setStatusLabel("Unavailable");
      setStages(["idle", "idle", "idle", "idle"]);
      setErrorMsg(toFriendlyUploadError(err));
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        inFlightRef.current = false;
        setNeedsVerificationInteraction(false);
        setPhase("idle");
      }
    }
  };

  const handlePlayHandOff = () => {
    if (!readyResult) return;
    onGenerated(readyResult, { startPlay: true });
  };

  const handleDirectDownload = async () => {
    if (!readyResult) return;
    try {
      if (readyResult.source === "audius" || !readyResult.audioBlob) {
        const { smBlob, smFilename } = buildStepManiaSmFile({
          title: readyResult.title,
          smText: readyResult.smText,
          audioFilename: readyResult.audioFilename,
        });
        const url = URL.createObjectURL(smBlob);
        const a = document.createElement("a");
        a.href = url;
        a.download = smFilename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
        onStatusToast?.(`Downloaded ${smFilename}`);
        return;
      }

      const { zipBlob, zipFilename } = await buildStepManiaZip({
        title: readyResult.title,
        smText: readyResult.smText,
        audioData: readyResult.audioBlob,
        audioFilename: readyResult.audioFilename,
        bannerData: readyResult.bannerData,
        backgroundData: readyResult.backgroundData,
        jacketData: readyResult.jacketData,
        jacketFilename: readyResult.jacketFilename,
      });
      const url = URL.createObjectURL(zipBlob);
      const a = document.createElement("a");
      a.href = url;
      a.download = zipFilename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
      onStatusToast?.(`Downloaded ${zipFilename}`);
    } catch {
      onStatusToast?.("Could not save your chart folder. Please try again.");
    }
  };

  const dropzoneUi = getDropzoneUiState(phase, needsVerificationInteraction);
  const showPipeline = Boolean(
    selectedFile || activeSongLabel || busy || errorMsg || readyResult,
  );
  const openFilePicker = () => {
    if (!canAcceptUpload(phase, inFlightRef.current)) return;
    inputRef.current?.click();
  };

  const handleSourceTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return;
    let next: SongSourceTab | null = null;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      next = sourceTab === "browse" ? "upload" : "browse";
    } else if (e.key === "Home") {
      next = "browse";
    } else if (e.key === "End") {
      next = "upload";
    }
    if (!next) return;
    e.preventDefault();
    setSourceTab(next);
    if (next === "browse") {
      browseTabRef.current?.focus();
    } else {
      uploadTabRef.current?.focus();
    }
  };

  const browseTabId = `${tabIdPrefix}-tab-browse`;
  const uploadTabId = `${tabIdPrefix}-tab-upload`;
  const browsePanelId = `${tabIdPrefix}-panel-browse`;
  const uploadPanelId = `${tabIdPrefix}-panel-upload`;

  return (
    <div>
      <div
        className={
          phase === "verifying" && needsVerificationInteraction
            ? "mb-4 rounded-xl border border-white/[0.14] bg-[#0A1122]/90 p-3.5 text-center space-y-2.5"
            : ""
        }
      >
        {phase === "verifying" && needsVerificationInteraction && (
          <div className="space-y-0.5">
            <div className="text-xs font-semibold text-[#F8FAFC]">
              Complete security verification to continue
            </div>
            <div className="text-xs text-[#94A3B8]">
              Your chart will start building as soon as the check below is
              approved.
            </div>
          </div>
        )}
        <div
          ref={turnstileRef}
          className="flex justify-center overflow-x-auto"
        />
      </div>
      <div className="space-y-4">
      <div
        role="tablist"
        aria-label="Song source"
        className="grid grid-cols-2 p-0.5 rounded-xl bg-[#06080C] border border-white/[0.1]"
      >
        <button
          ref={browseTabRef}
          id={browseTabId}
          type="button"
          role="tab"
          aria-selected={sourceTab === "browse"}
          aria-controls={browsePanelId}
          tabIndex={sourceTab === "browse" ? 0 : -1}
          onClick={() => setSourceTab("browse")}
          onKeyDown={handleSourceTabKeyDown}
          className={
            sourceTab === "browse"
              ? "min-h-[44px] sm:min-h-0 sm:h-8 rounded-lg bg-[#1E293B] border border-white/[0.18] text-xs font-semibold text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
              : "min-h-[44px] sm:min-h-0 sm:h-8 rounded-lg border border-transparent text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
          }
        >
          Search songs
        </button>
        <button
          ref={uploadTabRef}
          id={uploadTabId}
          type="button"
          role="tab"
          aria-selected={sourceTab === "upload"}
          aria-controls={uploadPanelId}
          tabIndex={sourceTab === "upload" ? 0 : -1}
          onClick={() => setSourceTab("upload")}
          onKeyDown={handleSourceTabKeyDown}
          className={
            sourceTab === "upload"
              ? "min-h-[44px] sm:min-h-0 sm:h-8 rounded-lg bg-[#1E293B] border border-white/[0.18] text-xs font-semibold text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
              : "min-h-[44px] sm:min-h-0 sm:h-8 rounded-lg border border-transparent text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
          }
        >
          Upload file
        </button>
      </div>

      {sourceTab === "browse" ? (
        <div
          id={browsePanelId}
          role="tabpanel"
          aria-labelledby={browseTabId}
        >
          <AudiusSongBrowser
            busy={busy}
            active={active && sourceTab === "browse"}
            activeTrackId={activeAudiusTrackId}
            onSelectTrack={(track) => void submitAudiusTrack(track)}
          />
        </div>
      ) : (
        <div
          id={uploadPanelId}
          role="tabpanel"
          aria-labelledby={uploadTabId}
        >
      {/* Drag & Drop Zone */}
      <div
        role="button"
        aria-disabled={dropzoneUi.ariaDisabled}
        tabIndex={dropzoneUi.tabIndex}
        onClick={openFilePicker}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            openFilePicker();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          if (!canAcceptUpload(phase, inFlightRef.current)) {
            if (e.dataTransfer) e.dataTransfer.dropEffect = "none";
            return;
          }
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragActive(false);
          if (!canAcceptUpload(phase, inFlightRef.current)) return;
          const file = e.dataTransfer.files?.[0];
          if (file) void submitFile(file);
        }}
        className={`rounded-2xl border border-dashed px-6 py-8 text-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
          busy
            ? "border-white/[0.08] bg-[#06080C]/60 opacity-65 cursor-not-allowed"
            : dragActive
              ? "border-[#38BDF8] bg-[#38BDF8]/10 cursor-pointer"
              : "border-white/[0.14] bg-[#06080C]/85 hover:border-white/30 cursor-pointer"
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          disabled={busy}
          accept=".mp3,.wav,.ogg,.flac,.m4a,audio/*"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f && canAcceptUpload(phase, inFlightRef.current)) {
              void submitFile(f);
            }
            e.target.value = "";
          }}
        />
        <div
          className={`w-11 h-11 mx-auto mb-3.5 rounded-xl bg-white/[0.04] border border-white/[0.09] flex items-center justify-center ${
            busy ? "text-[#94A3B8]" : "text-[#E2E8F0]"
          }`}
        >
          <svg
            width="20"
            height="20"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
            <polyline points="17 8 12 3 7 8" />
            <line x1="12" y1="3" x2="12" y2="15" />
          </svg>
        </div>
        <div className="text-base font-semibold text-[#F8FAFC]">
          {dropzoneUi.headline}
        </div>
        {!busy ? (
          <>
            <ul
              aria-label="Supported audio formats"
              className="mt-2.5 flex flex-wrap items-center justify-center gap-1.5"
            >
              {(["MP3", "WAV", "OGG", "FLAC", "M4A"] as const).map((fmt) => (
                <li
                  key={fmt}
                  className="px-2 py-0.5 rounded-md bg-white/[0.04] border border-white/[0.08] text-xs sc-mono text-[#94A3B8] leading-tight"
                >
                  {fmt}
                </li>
              ))}
            </ul>
            <p className="text-xs text-[#94A3B8] mt-2">
              Up to 6 minutes · We never save your audio.
            </p>
          </>
        ) : (
          <div className="text-sm text-[#94A3B8] mt-1">{dropzoneUi.subtext}</div>
        )}
        <span
          className={
            busy || readyResult
              ? "mt-4 inline-flex items-center justify-center h-9 px-4 rounded-xl text-xs font-semibold bg-white/[0.06] border border-white/[0.12] text-[#CBD5E1]"
              : "mt-4 inline-flex items-center justify-center h-9 px-4 btn-accent rounded-xl text-xs font-semibold"
          }
        >
          {dropzoneUi.ctaLabel}
        </span>
      </div>
        </div>
      )}

      {/* Progress Pipeline - revealed once a song starts, succeeds, or errors */}
      {showPipeline && (
        <div className="rounded-xl bg-[#06080C]/90 border border-white/[0.09] p-4 space-y-3">
          <div className="flex items-center justify-between text-xs gap-2">
            <span className="font-semibold text-[#F8FAFC] truncate">
              {activeSongLabel || selectedFile?.name || "Song status"}
            </span>
            <span
              className={`sc-mono tabular-nums shrink-0 ${
                readyResult
                  ? "text-[#34D399] font-semibold"
                  : phase === "verifying" && needsVerificationInteraction
                    ? "text-[#FBBF24] font-semibold"
                    : phase === "verifying" || phase === "checking" || generating
                      ? "text-[#7DD3FC] font-medium"
                      : "text-[#94A3B8]"
              }`}
            >
              {generating && elapsedSec > 0
                ? `${statusLabel} ${elapsedSec}s`
                : statusLabel}
            </span>
          </div>

          <div className="rounded-lg border border-white/[0.08] bg-[#070B12] overflow-hidden grid grid-cols-2 sm:grid-cols-4 text-xs">
            {STAGE_LABELS.map((label, idx) => {
              const st = stages[idx];
              const stateText =
                st === "done"
                  ? "Done"
                  : st === "running"
                    ? "Running…"
                    : st === "queued"
                      ? "Queued"
                      : "Waiting";
              const stateClass =
                st === "done"
                  ? "text-[#34D399] font-semibold"
                  : st === "running"
                    ? "text-[#7DD3FC] font-semibold"
                    : "text-[#94A3B8]";
              const cellBorder = [
                idx % 2 === 1 ? "border-l border-white/[0.08]" : "",
                idx >= 2 ? "border-t border-white/[0.08] sm:border-t-0" : "",
                idx > 0 ? "sm:border-l sm:border-white/[0.08]" : "",
              ]
                .filter(Boolean)
                .join(" ");
              return (
                <div key={label} className={`p-2.5 ${cellBorder}`}>
                  <div className="text-[#94A3B8] text-xs">{label}</div>
                  <div className={`sc-mono mt-1 inline-flex items-center gap-1 ${stateClass}`}>
                    {st === "done" && (
                      <svg
                        width="11"
                        height="11"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2.5"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        aria-hidden="true"
                      >
                        <polyline points="20 6 9 17 4 12" />
                      </svg>
                    )}
                    <span>{stateText}</span>
                  </div>
                </div>
              );
            })}
          </div>

          {busy && (
            <div className="flex items-center justify-between gap-3 text-xs text-[#94A3B8] pt-1">
              <span>
                {getBusyStatusHint(
                  elapsedSec,
                  phase,
                  needsVerificationInteraction,
                )}
              </span>
              <button
                type="button"
                onClick={resetProgress}
                className="min-h-[44px] sm:min-h-0 px-2 sm:px-0 inline-flex items-center rounded text-[#CBD5E1] hover:text-[#F8FAFC] underline underline-offset-4 cursor-pointer shrink-0 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                Cancel
              </button>
            </div>
          )}

          {errorMsg && (
            <div
              role="alert"
              className="rounded-lg bg-[#FF3B5C]/10 border border-[#FF3B5C]/35 p-3 text-xs text-[#F8FAFC] space-y-2"
            >
              <div>{errorMsg}</div>
              <div className="flex flex-wrap gap-2">
                <a
                  href="/download"
                  className="min-h-[44px] sm:min-h-0 inline-flex items-center px-3 py-1.5 rounded-lg sc-card-elev border border-white/[0.12] text-[#F8FAFC] hover:border-white/25 font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  Download Offline App
                </a>
              </div>
            </div>
          )}

          {readyResult && (
            <div className="pt-2 border-t border-white/[0.08] flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="text-[#34D399] font-medium">
                Chart ready
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handlePlayHandOff}
                  className="btn-accent min-h-[44px] sm:min-h-0 sm:h-8 px-3.5 rounded-lg font-semibold cursor-pointer inline-flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#06080C]"
                >
                  Play Your Song
                </button>
                <button
                  type="button"
                  onClick={() => void handleDirectDownload()}
                  title={
                    readyResult.source === "audius" || !readyResult.audioBlob
                      ? "Export StepMania chart (.sm)"
                      : "Export this song & chart folder (.zip) for StepMania"
                  }
                  className="min-h-[44px] sm:min-h-0 sm:h-8 px-3.5 rounded-lg sc-card-elev border border-white/[0.12] text-[#F8FAFC] hover:border-white/25 font-semibold cursor-pointer inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  {readyResult.source === "audius" || !readyResult.audioBlob
                    ? "Export .sm"
                    : "Export Chart"}
                </button>
              </div>
            </div>
          )}
        </div>
      )}
      </div>
    </div>
  );
}
