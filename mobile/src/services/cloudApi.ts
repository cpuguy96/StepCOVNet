import { requestPlayIntegrityToken } from "./playIntegrity";
import { UserFacingError } from "./userError";

export interface ChallengeResponse {
  nonce: string;
  expires_in_sec: number;
}

export interface CreateJobResponse {
  job_id: string;
}

export interface JobPollResponse {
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

export interface CloudApiError extends Error {
  status?: number;
  code?: "quota" | "offline" | "auth" | "server" | "timeout";
}

export interface CloudClientOptions {
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  requestIntegrityToken?: (nonce: string) => Promise<string>;
  /** Explicit override for unit tests only. Never pass a secret in release code. */
  devSecretOverride?: string;
  isReleaseBuildOverride?: boolean;
}

export const DEFAULT_API_BASE_URL = "https://stepcov.net";
export const MAX_POLL_ATTEMPTS = 90;
export const POLL_INTERVAL_MS = 2000;
export const MAX_TRANSIENT_POLL_ERRORS = 3;

export function getApiBaseUrl(override?: string): string {
  const raw =
    override ??
    (import.meta.env.VITE_API_BASE_URL as string | undefined) ??
    DEFAULT_API_BASE_URL;
  return raw.replace(/\/+$/, "");
}

/**
 * SECURITY GUARD:
 * When VITE_RELEASE_BUILD === "true" (Play Store .aab builds), Vite statically
 * replaces both env vars so this branch is dead-code-eliminated from the bundle.
 */
export function resolveDevSecret(
  isReleaseBuildOverride?: boolean,
  devSecretOverride?: string,
): string | null {
  const isRelease =
    isReleaseBuildOverride ?? import.meta.env.VITE_RELEASE_BUILD === "true";
  if (isRelease) {
    return null;
  }
  const secret =
    devSecretOverride ??
    (import.meta.env.VITE_MOBILE_DEV_SECRET as string | undefined);
  const trimmed = secret?.trim() ?? "";
  return trimmed.length > 0 ? trimmed : null;
}

const CLOUD_API_ERRORS = new WeakSet<object>();
const VALID_JOB_STATUSES = new Set<JobPollResponse["status"]>([
  "queued",
  "running",
  "completed",
  "failed",
]);

export function isCloudApiError(err: unknown): err is CloudApiError {
  return typeof err === "object" && err !== null && CLOUD_API_ERRORS.has(err);
}

function isAbortError(err: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) return true;
  return err instanceof Error && err.name === "AbortError";
}

function makeAbortError(): Error {
  const err = new Error("Cancelled");
  err.name = "AbortError";
  return err;
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    return Promise.reject(makeAbortError());
  }
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(makeAbortError());
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function makeApiError(
  message: string,
  status?: number,
  code?: CloudApiError["code"],
): CloudApiError {
  const err = new UserFacingError(message) as CloudApiError;
  err.status = status;
  err.code = code;
  CLOUD_API_ERRORS.add(err);
  return err;
}

async function readErrorBody(res: Response): Promise<string | undefined> {
  try {
    const body = (await res.json()) as { error?: unknown; detail?: unknown } | null;
    if (!body || typeof body !== "object") return undefined;
    if (typeof body.error === "string" && body.error.trim()) return body.error.trim();
    if (typeof body.detail === "string" && body.detail.trim()) return body.detail.trim();
    return undefined;
  } catch {
    return undefined;
  }
}

export async function fetchMobileChallenge(
  options: CloudClientOptions = {},
  signal?: AbortSignal,
): Promise<ChallengeResponse> {
  const fetchFn = options.fetchImpl ?? fetch;
  const baseUrl = getApiBaseUrl(options.baseUrl);
  let res: Response;
  try {
    res = await fetchFn(`${baseUrl}/api/mobile/challenge`, {
      method: "GET",
      headers: {
        "X-Client-Platform": "android",
      },
      signal,
    });
  } catch (err) {
    if (isAbortError(err, signal)) throw err;
    throw makeApiError(
      "You appear to be offline. Connect to the internet to generate a new chart.",
      undefined,
      "offline",
    );
  }
  if (!res.ok) {
    const msg = await readErrorBody(res);
    throw makeApiError(
      msg || "Could not verify right now. Please try again.",
      res.status,
      res.status === 429 ? "quota" : "server",
    );
  }
  const data = (await res.json().catch(() => null)) as Partial<ChallengeResponse> | null;
  if (typeof data?.nonce !== "string" || !data.nonce.trim()) {
    throw makeApiError("Could not verify your device. Please try again.", res.status, "server");
  }
  return {
    nonce: data.nonce.trim(),
    expires_in_sec:
      typeof data.expires_in_sec === "number" &&
      Number.isFinite(data.expires_in_sec) &&
      data.expires_in_sec > 0
        ? data.expires_in_sec
        : 120,
  };
}

export async function createMobileJob(
  input: {
    audioBlob: Blob;
    filename: string;
    title: string;
    mimeType: string;
    signal?: AbortSignal;
  },
  options: CloudClientOptions = {},
): Promise<CreateJobResponse> {
  const fetchFn = options.fetchImpl ?? fetch;
  const baseUrl = getApiBaseUrl(options.baseUrl);
  const devSecret = resolveDevSecret(
    options.isReleaseBuildOverride,
    options.devSecretOverride,
  );

  const headers: Record<string, string> = {
    "Content-Type": input.mimeType || "application/octet-stream",
    "X-Audio-Filename": encodeURIComponent(input.filename),
    "X-Song-Title": encodeURIComponent(input.title),
    "X-Client-Platform": "android",
  };

  if (devSecret) {
    headers["X-Mobile-Dev-Secret"] = devSecret;
  } else {
    const challenge = await fetchMobileChallenge(options, input.signal);
    const getToken = options.requestIntegrityToken ?? requestPlayIntegrityToken;
    let integrityToken: string;
    try {
      integrityToken = await getToken(challenge.nonce);
    } catch (err) {
      if (isAbortError(err, input.signal) || isCloudApiError(err)) {
        throw err;
      }
      throw makeApiError(
        "Could not verify the app. Update StepCOVNet and try again.",
        undefined,
        "auth",
      );
    }
    if (input.signal?.aborted) {
      throw makeAbortError();
    }
    if (typeof integrityToken !== "string" || !integrityToken.trim()) {
      throw makeApiError(
        "Could not verify the app. Update StepCOVNet and try again.",
        undefined,
        "auth",
      );
    }
    headers["X-Mobile-Nonce"] = challenge.nonce;
    headers["X-Play-Integrity-Token"] = integrityToken.trim();
  }

  let res: Response;
  try {
    res = await fetchFn(`${baseUrl}/api/mobile/jobs`, {
      method: "POST",
      headers,
      body: input.audioBlob,
      signal: input.signal,
    });
  } catch (err) {
    if (isAbortError(err, input.signal)) throw err;
    throw makeApiError(
      "Could not reach stepcov.net. Check your connection and try again.",
      undefined,
      "offline",
    );
  }

  if (!res.ok) {
    const apiMsg = await readErrorBody(res);
    if (res.status === 429) {
      throw makeApiError(
        apiMsg ||
          "Daily chart limit reached. Try again tomorrow, or play your saved songs.",
        429,
        "quota",
      );
    }
    if (res.status === 401 || res.status === 403) {
      throw makeApiError(
        apiMsg || "Could not verify the app. Update StepCOVNet and try again.",
        res.status,
        "auth",
      );
    }
    if (res.status === 413) {
      throw makeApiError(
        apiMsg || "This song is over 25 MB. Choose a smaller file.",
        413,
        "server",
      );
    }
    if (res.status === 503 || res.status === 404) {
      throw makeApiError(
        apiMsg || "Chart service is busy. Please try again shortly.",
        res.status,
        "server",
      );
    }
    throw makeApiError(
      apiMsg || "Could not upload your song right now. Please try again.",
      res.status,
      "server",
    );
  }

  const body = (await res.json().catch(() => null)) as { job_id?: string } | null;
  if (typeof body?.job_id !== "string" || !body.job_id.trim()) {
    throw makeApiError("Could not start making your chart. Please try again.", res.status, "server");
  }
  return { job_id: body.job_id.trim() };
}

export async function getMobileJobStatus(
  jobId: string,
  options: CloudClientOptions = {},
  signal?: AbortSignal,
): Promise<JobPollResponse> {
  const fetchFn = options.fetchImpl ?? fetch;
  const baseUrl = getApiBaseUrl(options.baseUrl);
  let res: Response;
  try {
    res = await fetchFn(
      `${baseUrl}/api/mobile/jobs/${encodeURIComponent(jobId)}`,
      {
        method: "GET",
        headers: { "X-Client-Platform": "android" },
        signal,
      },
    );
  } catch (err) {
    if (isAbortError(err, signal)) throw err;
    throw makeApiError(
      "Lost connection while checking your chart. Check your internet and try again.",
      undefined,
      "offline",
    );
  }
  if (!res.ok) {
    const apiMsg = await readErrorBody(res);
    throw makeApiError(
      apiMsg || "Could not check chart progress right now. Please try again.",
      res.status,
      res.status === 429 ? "quota" : "server",
    );
  }
  const parsed = (await res.json().catch(() => null)) as JobPollResponse | null;
  if (
    !parsed ||
    typeof parsed !== "object" ||
    Array.isArray(parsed) ||
    typeof parsed.status !== "string" ||
    !VALID_JOB_STATUSES.has(parsed.status as JobPollResponse["status"])
  ) {
    throw makeApiError(
      "Could not check chart progress right now. Please try again.",
      res.status,
      "server",
    );
  }
  const sanitized: JobPollResponse = {
    ...parsed,
    status: parsed.status,
  };
  if (
    typeof sanitized.bpm !== "number" ||
    !Number.isFinite(sanitized.bpm) ||
    sanitized.bpm <= 0
  ) {
    delete sanitized.bpm;
  }
  if (
    typeof sanitized.stage !== "number" ||
    !Number.isFinite(sanitized.stage) ||
    sanitized.stage < 0
  ) {
    delete sanitized.stage;
  }
  return sanitized;
}

export async function pollMobileJobUntilDone(
  jobId: string,
  options: CloudClientOptions & {
    signal?: AbortSignal;
    onProgress?: (info: { attempt: number; status: JobPollResponse["status"]; stage?: number }) => void;
    pollIntervalMs?: number;
    maxAttempts?: number;
    sleepFn?: (ms: number) => Promise<void>;
  } = {},
): Promise<JobPollResponse> {
  const maxAttempts =
    typeof options.maxAttempts === "number" &&
    Number.isFinite(options.maxAttempts) &&
    options.maxAttempts >= 1
      ? Math.floor(options.maxAttempts)
      : MAX_POLL_ATTEMPTS;
  const intervalMs =
    typeof options.pollIntervalMs === "number" &&
    Number.isFinite(options.pollIntervalMs) &&
    options.pollIntervalMs >= 0
      ? options.pollIntervalMs
      : POLL_INTERVAL_MS;
  const sleep =
    options.sleepFn ?? ((ms: number) => sleepWithAbort(ms, options.signal));

  let transientErrors = 0;

  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    if (options.signal?.aborted) {
      throw makeAbortError();
    }
    if (attempt > 0) {
      await sleep(intervalMs);
      if (options.signal?.aborted) {
        throw makeAbortError();
      }
    }

    let poll: JobPollResponse;
    try {
      poll = await getMobileJobStatus(jobId, options, options.signal);
    } catch (err) {
      if (options.signal?.aborted) throw makeAbortError();
      const apiErr = err as CloudApiError;
      const isTransient = apiErr.code === "offline" || (apiErr.status !== undefined && apiErr.status >= 500);
      if (isTransient && transientErrors < MAX_TRANSIENT_POLL_ERRORS - 1) {
        transientErrors += 1;
        continue;
      }
      throw err;
    }

    transientErrors = 0;
    options.onProgress?.({ attempt, status: poll.status, stage: poll.stage });

    if (poll.status === "failed") {
      const pollError =
        typeof poll.error === "string" && poll.error.trim()
          ? poll.error.trim()
          : undefined;
      throw makeApiError(
        pollError || "Could not make a chart for this song. Please try again.",
        undefined,
        "server",
      );
    }
    if (poll.status === "completed") {
      if (typeof poll.sm_text !== "string" || !poll.sm_text.trim()) {
        throw makeApiError(
          "Could not build a chart for this song. Please try again.",
          undefined,
          "server",
        );
      }
      return poll;
    }
  }

  throw makeApiError(
    "This took longer than expected. Check your connection and try again.",
    undefined,
    "timeout",
  );
}
