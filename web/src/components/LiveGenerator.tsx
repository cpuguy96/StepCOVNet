import { useEffect, useRef, useState } from "react";
import { base64ToUint8Array, buildStepManiaZip } from "./chart/SmPackager";

export interface GeneratedChartResult {
  title: string;
  smText: string;
  audioUrl: string;
  audioFilename: string;
  audioBlob: Blob;
  bpm: number;
  bannerData?: Uint8Array | null;
  backgroundData?: Uint8Array | null;
  jacketData?: Uint8Array | null;
  jacketFilename?: string;
}

export interface LiveGeneratorProps {
  disabled?: boolean;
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
  return "Usually takes 15-30s (up to a minute on the first song).";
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
  onGenerated,
  onBackToStudio,
  onStatusToast,
  onBusyChange,
  onInteractionNeeded,
}: LiveGeneratorProps) {
  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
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
  const turnstileRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const inFlightRef = useRef(false);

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
    return (
      <div className="rounded-2xl border border-white/[0.1] bg-[#06080C]/90 px-6 py-8 sm:py-10 text-center space-y-5">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/[0.05] border border-white/[0.12] text-xs sc-mono font-medium text-[#CBD5E1]">
          <span
            className="w-1.5 h-1.5 rounded-full bg-[#94A3B8]"
            aria-hidden="true"
          />
          <span>Coming Soon</span>
        </div>

        <div className="space-y-2 max-w-md mx-auto">
          <h2 className="sc-display text-xl sm:text-2xl font-bold tracking-[-0.02em] text-[#F8FAFC]">
            Browser song upload is coming soon
          </h2>
          <p className="text-sm text-[#CBD5E1] leading-relaxed">
            Online audio upload is not live yet. Chart any of your own songs
            right now with the free offline desktop app, Google Colab, or the
            CLI.
          </p>
        </div>

        <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1 text-sm">
          <a
            href="/download"
            className="btn-accent px-4 py-2.5 rounded-xl font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#06080C]"
          >
            Download Desktop App
          </a>
          <a
            href="https://colab.research.google.com/github/cpuguy96/StepCOVNet/blob/master/notebooks/generate_charts_colab.ipynb"
            target="_blank"
            rel="noopener noreferrer"
            className="px-4 py-2.5 rounded-xl bg-white/[0.05] border border-white/[0.14] text-[#F8FAFC] hover:bg-white/[0.09] hover:border-white/25 font-semibold transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            Open in Google Colab
          </a>
        </div>

        {onBackToStudio && (
          <div className="pt-4 border-t border-white/[0.07] text-xs text-[#94A3B8]">
            Want to test chart quality first?{" "}
            <button
              type="button"
              onClick={onBackToStudio}
              className="text-[#CBD5E1] hover:text-[#F8FAFC] underline decoration-white/30 hover:decoration-white/60 underline-offset-4 font-medium cursor-pointer transition rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              Play sample tracks
            </button>
          </div>
        )}
      </div>
    );
  }

  const obtainTurnstileToken = async (signal: AbortSignal): Promise<string> => {
    if (!TURNSTILE_SITE_KEY) {
      throw new UserFacingError(
        "Online upload isn't available on this page right now. Try the free offline app instead.",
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
    setSelectedFile(file);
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
              "Hourly online limit reached. Download the free offline app or use Google Colab for unlimited songs.",
          );
        }
        if (createRes.status === 503 || createRes.status === 404) {
          throw new UserFacingError(
            apiMessage ||
              "Online chart creation isn't available right now. Try a sample song or the free offline app.",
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

      let transientErrors = 0;
      setStatusLabel(cached ? "Loading cached chart…" : "Generating…");
      applyStageIndex(cached ? 2 : 0);

      for (let attempt = 0; attempt < MAX_POLL_ATTEMPTS; attempt++) {
        if (controller.signal.aborted) return;
        if (!(cached && attempt === 0)) {
          await new Promise((r) => setTimeout(r, 2000));
        }
        if (controller.signal.aborted) return;

        let pollRes: Response;
        try {
          pollRes = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
            signal: controller.signal,
          });
        } catch {
          if (controller.signal.aborted) return;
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
        const poll = (await pollRes.json().catch(() => null)) as {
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
        } | null;
        if (controller.signal.aborted) return;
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
          return;
        }
        const elapsedNowSec = (performance.now() - startedAt) / 1000;
        const nextStage =
          elapsedNowSec >= 25 ? 2 : elapsedNowSec >= 10 ? 1 : 0;
        applyStageIndex(nextStage);
      }

      throw new UserFacingError(
        "This took longer than expected. Try again, or use the free offline app.",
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
  const showPipeline = Boolean(selectedFile || busy || errorMsg || readyResult);
  const openFilePicker = () => {
    if (!canAcceptUpload(phase, inFlightRef.current)) return;
    inputRef.current?.click();
  };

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
              Complete security verification to upload
            </div>
            <div className="text-xs text-[#94A3B8]">
              Your song will start uploading as soon as the check below is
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
            busy
              ? "mt-4 inline-flex items-center justify-center h-9 px-4 rounded-xl text-xs font-semibold bg-white/[0.06] border border-white/[0.12] text-[#94A3B8]"
              : "mt-4 inline-flex items-center justify-center h-9 px-4 btn-accent rounded-xl text-xs font-semibold"
          }
        >
          {dropzoneUi.ctaLabel}
        </span>
      </div>

      {/* Progress Pipeline — revealed once an upload starts, succeeds, or errors */}
      {showPipeline && (
        <div className="rounded-xl bg-[#06080C]/90 border border-white/[0.09] p-4 space-y-3">
          <div className="flex items-center justify-between text-xs gap-2">
            <span className="font-semibold text-[#F8FAFC] truncate">
              {selectedFile ? selectedFile.name : "Upload status"}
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
                className="rounded text-[#CBD5E1] hover:text-[#F8FAFC] underline underline-offset-4 cursor-pointer shrink-0 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                Cancel
              </button>
            </div>
          )}

          {errorMsg && (
            <div className="rounded-lg bg-[#FF3B5C]/10 border border-[#FF3B5C]/35 p-3 text-xs text-[#F8FAFC] space-y-2">
              <div>{errorMsg}</div>
              <div className="flex flex-wrap gap-2">
                <a
                  href="/download"
                  className="px-3 py-1.5 rounded-lg sc-card-elev border border-white/[0.12] text-[#F8FAFC] hover:border-white/25 font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
                  className="btn-accent h-8 px-3.5 rounded-lg font-semibold cursor-pointer inline-flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#06080C]"
                >
                  Play Your Song
                </button>
                <button
                  type="button"
                  onClick={() => void handleDirectDownload()}
                  title="Export this song & chart folder (.zip) for StepMania"
                  className="h-8 px-3.5 rounded-lg sc-card-elev border border-white/[0.12] text-[#F8FAFC] hover:border-white/25 font-semibold cursor-pointer inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  Export Chart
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
