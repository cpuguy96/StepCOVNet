import {
  cacheCompletedJobResult,
  type ChartCacheEnv,
  createCachedJobToken,
  decodeRequestedTitle,
  isCachedJobId,
  lookupCachedChart,
  readAudioForCacheLookup,
  recordPendingJobHash,
  resolveCachedJobPoll,
  runBackgroundOrAwait,
} from "../lib/chartCache";
import {
  constantTimeEqual,
  generateMobileNonce,
  verifyPlayIntegrityToken,
} from "../lib/playIntegrity";
import {
  checkAndIncrementIpQuota,
  checkPollIpRate,
  MAX_AUDIO_BYTES,
} from "../lib/rateLimit";

export interface MobileJobsEnv extends ChartCacheEnv {
  UPLOAD_ENABLED?: string;
  RATE_LIMIT_KV?: KVNamespace;
  MODAL_INGRESS_URL?: string;
  MODAL_API_SECRET?: string;
  GOOGLE_PLAY_INTEGRITY_SA_JSON?: string;
  MOBILE_DEV_SECRET?: string;
}

export const MOBILE_NONCE_TTL_SEC = 300;
const MOBILE_NONCE_PREFIX = "mob:nonce:";
const SAFE_NONCE_RE = /^[A-Za-z0-9_-]{16,128}$/;
const DIGITS_ONLY_RE = /^\d+$/;
const SAFE_JOB_ID_RE = /^[a-zA-Z0-9_-]{4,128}$/;
const POST_UPSTREAM_TIMEOUT_MS = 30_000;
const POLL_UPSTREAM_TIMEOUT_MS = 15_000;

export const ALLOWED_MOBILE_ORIGINS: ReadonlySet<string> = new Set([
  "https://localhost",
  "capacitor://localhost",
]);

export const ALLOWED_MOBILE_DEV_ORIGINS: ReadonlySet<string> = new Set([
  "http://localhost",
  "http://127.0.0.1:5175",
  "http://localhost:5175",
]);

const ALLOWED_CORS_HEADERS = [
  "Content-Type",
  "X-Audio-Filename",
  "X-Song-Title",
  "X-Client-Platform",
  "X-Mobile-Nonce",
  "X-Play-Integrity-Token",
  "X-Mobile-Dev-Secret",
].join(", ");

interface CorsCheckResult {
  allowed: boolean;
  headers: Record<string, string>;
}

function checkMobileCors(request: Request, env: MobileJobsEnv): CorsCheckResult {
  const origin = request.headers.get("Origin");
  if (origin === null) {
    return { allowed: true, headers: {} };
  }
  const trimmed = origin.trim();
  const isDevEnabled = Boolean(env.MOBILE_DEV_SECRET?.trim());
  const isAllowed =
    ALLOWED_MOBILE_ORIGINS.has(trimmed) ||
    (isDevEnabled && ALLOWED_MOBILE_DEV_ORIGINS.has(trimmed));
  if (!isAllowed) {
    return { allowed: false, headers: {} };
  }
  return {
    allowed: true,
    headers: {
      "Access-Control-Allow-Origin": trimmed,
      Vary: "Origin",
    },
  };
}

function jsonResponse(
  body: unknown,
  status = 200,
  extraHeaders?: Record<string, string>,
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      ...extraHeaders,
    },
  });
}

function preflightResponse(
  allowedMethods: string,
  corsHeaders: Record<string, string>,
): Response {
  return new Response(null, {
    status: 204,
    headers: {
      ...corsHeaders,
      "Access-Control-Allow-Methods": allowedMethods,
      "Access-Control-Allow-Headers": ALLOWED_CORS_HEADERS,
      "Access-Control-Max-Age": "86400",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
    },
  });
}

function logMobileEvent(
  level: "warn" | "error",
  payload: Record<string, unknown>,
): void {
  const line = JSON.stringify(payload);
  if (level === "error") {
    console.error(line);
  } else {
    console.warn(line);
  }
}

function createByteLimitedStream(
  body: ReadableStream<Uint8Array>,
  maxBytes: number,
  onLimitExceeded: () => void,
): ReadableStream<Uint8Array> {
  let received = 0;
  const transformer = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      received += chunk.byteLength;
      if (received > maxBytes) {
        onLimitExceeded();
        controller.error(new Error("PAYLOAD_TOO_LARGE"));
        return;
      }
      controller.enqueue(chunk);
    },
  });
  return body.pipeThrough(transformer);
}

interface MobileAuthResult {
  ok: boolean;
  status?: 403 | 501;
  error?: string;
  method?: "dev_secret" | "play_integrity";
  reason?: string;
  detail?: string;
}

async function authenticateMobileRequest(
  request: Request,
  env: MobileJobsEnv,
  fetchImpl: typeof fetch,
): Promise<MobileAuthResult> {
  const devSecretHeader = request.headers.get("X-Mobile-Dev-Secret");
  if (devSecretHeader !== null) {
    const configuredSecret = env.MOBILE_DEV_SECRET?.trim() || "";
    if (!configuredSecret) {
      return {
        ok: false,
        status: 403,
        error: "Device verification failed.",
        reason: "dev_secret_unconfigured",
      };
    }
    if (
      !devSecretHeader ||
      !(await constantTimeEqual(devSecretHeader, configuredSecret))
    ) {
      return {
        ok: false,
        status: 403,
        error: "Device verification failed.",
        reason: "dev_secret_mismatch",
      };
    }
    return { ok: true, method: "dev_secret" };
  }

  const platform = (request.headers.get("X-Client-Platform") ?? "")
    .trim()
    .toLowerCase();

  if (platform === "ios") {
    return {
      ok: false,
      status: 501,
      error: "iOS app attestation is not supported yet.",
      reason: "ios_not_implemented",
    };
  }

  if (platform !== "android") {
    return {
      ok: false,
      status: 403,
      error: "Device verification failed.",
      reason: "unsupported_platform",
    };
  }

  if (!env.GOOGLE_PLAY_INTEGRITY_SA_JSON?.trim()) {
    return {
      ok: false,
      status: 403,
      error: "Device verification failed.",
      reason: "play_integrity_unconfigured",
    };
  }

  const nonce = (request.headers.get("X-Mobile-Nonce") ?? "").trim();
  const integrityToken = (
    request.headers.get("X-Play-Integrity-Token") ?? ""
  ).trim();
  if (!nonce || !SAFE_NONCE_RE.test(nonce) || !integrityToken) {
    return {
      ok: false,
      status: 403,
      error: "Device verification failed.",
      reason: "missing_attestation_headers",
    };
  }

  const kv = env.RATE_LIMIT_KV;
  if (!kv) {
    return {
      ok: false,
      status: 403,
      error: "Device verification failed.",
      reason: "kv_missing",
    };
  }

  const nonceKey = `${MOBILE_NONCE_PREFIX}${nonce}`;
  const storedNonce = await kv.get(nonceKey);
  if (storedNonce !== "1") {
    return {
      ok: false,
      status: 403,
      error: "Device verification failed.",
      reason: "nonce_missing_or_replayed",
    };
  }
  // Consume nonce before calling Google Play Integrity API (best-effort single-use under KV semantics).
  await kv.delete(nonceKey);

  const verdict = await verifyPlayIntegrityToken(
    env.GOOGLE_PLAY_INTEGRITY_SA_JSON,
    integrityToken,
    nonce,
    fetchImpl,
  );
  if (!verdict.ok) {
    return {
      ok: false,
      status: 403,
      error: "Device verification failed.",
      reason: verdict.reason ?? "play_integrity_failed",
      ...(verdict.detail ? { detail: verdict.detail } : {}),
    };
  }

  return { ok: true, method: "play_integrity" };
}

/**
 * GET /api/mobile/challenge
 * Issues a single-use 32-byte base64url nonce stored in RATE_LIMIT_KV for 300s.
 */
export async function handleMobileChallenge(
  request: Request,
  env: MobileJobsEnv,
): Promise<Response> {
  const cors = checkMobileCors(request, env);
  if (!cors.allowed) {
    logMobileEvent("warn", {
      event: "mobile_cors_rejected",
      route: "/api/mobile/challenge",
      method: request.method,
    });
    return jsonResponse({ error: "Origin not allowed." }, 403);
  }

  if (request.method === "OPTIONS") {
    return preflightResponse("GET, OPTIONS", cors.headers);
  }

  if (request.method !== "GET") {
    return jsonResponse({ error: "Method not allowed." }, 405, {
      Allow: "GET, OPTIONS",
      ...cors.headers,
    });
  }

  if (env.UPLOAD_ENABLED !== "true" || !env.RATE_LIMIT_KV) {
    return jsonResponse(
      { error: "Mobile generation backend is not configured yet." },
      503,
      cors.headers,
    );
  }

  const clientIp = request.headers.get("CF-Connecting-IP") || "";
  const rate = await checkPollIpRate(env.RATE_LIMIT_KV, clientIp);
  if (!rate.allowed) {
    return jsonResponse(
      {
        error: "Too many challenge requests. Please slow down.",
        retry_after_sec: rate.retryAfterSec,
      },
      429,
      {
        "Retry-After": String(rate.retryAfterSec),
        ...cors.headers,
      },
    );
  }

  const nonce = generateMobileNonce();
  await env.RATE_LIMIT_KV.put(`${MOBILE_NONCE_PREFIX}${nonce}`, "1", {
    expirationTtl: MOBILE_NONCE_TTL_SEC,
  });

  return jsonResponse(
    {
      nonce,
      expires_in_sec: MOBILE_NONCE_TTL_SEC,
    },
    200,
    cors.headers,
  );
}

/**
 * POST /api/mobile/jobs
 * Verifies Play Integrity (Android) or constant-time dev secret, enforces the
 * shared 100/day Modal cap and 25 MB byte-limited stream, and forwards to Modal.
 */
export async function handleMobileJobCreate(
  request: Request,
  env: MobileJobsEnv,
  fetchImpl: typeof fetch = fetch,
  ctx?: ExecutionContext,
): Promise<Response> {
  const cors = checkMobileCors(request, env);
  if (!cors.allowed) {
    logMobileEvent("warn", {
      event: "mobile_cors_rejected",
      route: "/api/mobile/jobs",
      method: request.method,
    });
    return jsonResponse({ error: "Origin not allowed." }, 403);
  }

  if (request.method === "OPTIONS") {
    return preflightResponse("POST, OPTIONS", cors.headers);
  }

  if (request.method !== "POST") {
    return jsonResponse({ error: "Method not allowed." }, 405, {
      Allow: "POST, OPTIONS",
      ...cors.headers,
    });
  }

  if (env.UPLOAD_ENABLED !== "true") {
    return jsonResponse(
      { error: "Online song upload is coming soon." },
      503,
      cors.headers,
    );
  }

  const hasMobileAuth = Boolean(
    env.GOOGLE_PLAY_INTEGRITY_SA_JSON?.trim() || env.MOBILE_DEV_SECRET?.trim(),
  );
  if (
    !env.MODAL_INGRESS_URL ||
    !env.MODAL_API_SECRET ||
    !env.RATE_LIMIT_KV ||
    !hasMobileAuth
  ) {
    return jsonResponse(
      { error: "Mobile generation backend is not configured yet." },
      503,
      cors.headers,
    );
  }

  let declaredContentLength: number | null = null;
  const contentLengthHeader = request.headers.get("Content-Length");
  if (contentLengthHeader !== null) {
    const trimmed = contentLengthHeader.trim();
    if (!DIGITS_ONLY_RE.test(trimmed)) {
      return jsonResponse(
        { error: "Invalid Content-Length header." },
        400,
        cors.headers,
      );
    }
    const contentLength = Number.parseInt(trimmed, 10);
    if (!Number.isFinite(contentLength) || contentLength <= 0) {
      return jsonResponse(
        { error: "Invalid Content-Length header." },
        400,
        cors.headers,
      );
    }
    if (contentLength > MAX_AUDIO_BYTES) {
      return jsonResponse(
        { error: "Audio file exceeds 25 MB limit." },
        413,
        cors.headers,
      );
    }
    declaredContentLength = contentLength;
  }

  if (!request.body) {
    return jsonResponse({ error: "Missing audio payload." }, 400, cors.headers);
  }

  const auth = await authenticateMobileRequest(request, env, fetchImpl);
  if (!auth.ok) {
    logMobileEvent("warn", {
      event: "mobile_auth_failed",
      route: "/api/mobile/jobs",
      platform: (request.headers.get("X-Client-Platform") ?? "")
        .trim()
        .toLowerCase(),
      reason: auth.reason ?? "unknown",
      ...(auth.detail ? { detail: auth.detail } : {}),
    });
    return jsonResponse(
      { error: auth.error ?? "Device verification failed." },
      auth.status ?? 403,
      cors.headers,
    );
  }

  const clientIp = request.headers.get("CF-Connecting-IP") || "";
  const filename = request.headers.get("X-Audio-Filename");
  const songTitle = request.headers.get("X-Song-Title");

  let audioSha256: string | null = null;
  let bufferedAudio: Uint8Array<ArrayBuffer> | null = null;
  let passthroughStream: ReadableStream<Uint8Array> = request.body;
  if (env.CHART_CACHE_KV) {
    try {
      const read = await readAudioForCacheLookup(
        request.body,
        declaredContentLength,
      );
      if (read.kind === "buffered") {
        bufferedAudio = read.bytes;
        audioSha256 = read.bytes.byteLength > 0 ? read.sha256 : null;
      } else {
        passthroughStream = read.stream;
      }
    } catch (err) {
      if (err instanceof Error && err.message === "PAYLOAD_TOO_LARGE") {
        return jsonResponse(
          { error: "Audio file exceeds 25 MB limit." },
          413,
          cors.headers,
        );
      }
      return jsonResponse(
        { error: "Failed to read audio payload." },
        400,
        cors.headers,
      );
    }

    if (audioSha256) {
      const cached = await lookupCachedChart(env, audioSha256);
      if (cached) {
        const pollQuota = await checkPollIpRate(env.RATE_LIMIT_KV, clientIp);
        if (!pollQuota.allowed) {
          return jsonResponse(
            {
              error: "Too many requests. Please slow down.",
              retry_after_sec: pollQuota.retryAfterSec,
            },
            429,
            {
              "Retry-After": String(pollQuota.retryAfterSec),
              ...cors.headers,
            },
          );
        }
        const cachedJobId = await createCachedJobToken(
          env,
          audioSha256,
          decodeRequestedTitle(songTitle, filename),
          ctx,
        );
        if (cachedJobId) {
          return jsonResponse(
            { job_id: cachedJobId, status: "queued", cached: true },
            200,
            { ...cors.headers, "X-StepCOVNet-Cache": "HIT" },
          );
        }
      }
    }
  }

  const quota = await checkAndIncrementIpQuota(env.RATE_LIMIT_KV, clientIp);
  if (!quota.allowed) {
    const errorMsg =
      quota.reason === "global_daily"
        ? "Today's free online generation capacity is full and resets at midnight UTC."
        : "Online generation quota reached. Please try again later.";
    return jsonResponse(
      {
        error: errorMsg,
        retry_after_sec: quota.retryAfterSec,
      },
      429,
      {
        "Retry-After": String(quota.retryAfterSec),
        ...cors.headers,
      },
    );
  }

  const targetUrl = `${env.MODAL_INGRESS_URL.replace(/\/+$/, "")}/jobs`;
  const upstreamHeaders = new Headers();
  upstreamHeaders.set("Authorization", `Bearer ${env.MODAL_API_SECRET}`);
  upstreamHeaders.set(
    "Content-Type",
    request.headers.get("Content-Type") || "application/octet-stream",
  );
  if (filename) upstreamHeaders.set("X-Audio-Filename", filename);
  if (songTitle) upstreamHeaders.set("X-Song-Title", songTitle);

  let limitExceeded = false;
  const upstreamBody: BodyInit =
    bufferedAudio !== null
      ? bufferedAudio
      : createByteLimitedStream(passthroughStream, MAX_AUDIO_BYTES, () => {
          limitExceeded = true;
        });

  let upstreamRes: Response;
  try {
    upstreamRes = await fetchImpl(targetUrl, {
      method: "POST",
      headers: upstreamHeaders,
      body: upstreamBody,
      redirect: "manual",
      signal: AbortSignal.timeout(POST_UPSTREAM_TIMEOUT_MS),
      ...(bufferedAudio === null
        ? ({ duplex: "half" } as Record<string, unknown>)
        : {}),
    });
  } catch (err) {
    const errCause =
      err instanceof Error && "cause" in err
        ? (err as { cause?: unknown }).cause
        : null;
    if (
      limitExceeded ||
      (err instanceof Error && err.message === "PAYLOAD_TOO_LARGE") ||
      (errCause instanceof Error && errCause.message === "PAYLOAD_TOO_LARGE")
    ) {
      return jsonResponse(
        { error: "Audio file exceeds 25 MB limit." },
        413,
        cors.headers,
      );
    }
    logMobileEvent("error", {
      event: "mobile_upstream_error",
      route: "/api/mobile/jobs",
      message: err instanceof Error ? err.message : String(err),
    });
    return jsonResponse(
      { error: "Generation service is temporarily unavailable." },
      502,
      cors.headers,
    );
  }

  const upstreamType = upstreamRes.headers.get("Content-Type") || "";
  if (upstreamType.includes("application/json")) {
    const payload = await upstreamRes.text();
    if (upstreamRes.ok && audioSha256 && env.CHART_CACHE_KV) {
      try {
        const created = JSON.parse(payload) as { job_id?: unknown };
        if (typeof created.job_id === "string" && SAFE_JOB_ID_RE.test(created.job_id)) {
          await runBackgroundOrAwait(
            ctx,
            recordPendingJobHash(env, created.job_id, audioSha256),
            "chart_cache_meta_write_error",
          );
        }
      } catch {
        // Ignore non-parseable upstream JSON when recording cache metadata
      }
    }
    return new Response(payload, {
      status: upstreamRes.status,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        ...cors.headers,
        ...(env.CHART_CACHE_KV ? { "X-StepCOVNet-Cache": "MISS" } : {}),
      },
    });
  }

  logMobileEvent("warn", {
    event: "mobile_upstream_non_json",
    route: "/api/mobile/jobs",
    status: upstreamRes.status,
  });
  return jsonResponse(
    {
      error:
        upstreamRes.status >= 500
          ? "Generation service returned an unexpected error."
          : `Request failed (${upstreamRes.status}).`,
    },
    upstreamRes.ok ? 502 : upstreamRes.status,
    cors.headers,
  );
}

/**
 * GET /api/mobile/jobs/:id
 * Polls Modal CPU ingress for async job status and finished `.sm` payload.
 */
export async function handleMobileJobPoll(
  request: Request,
  env: MobileJobsEnv,
  rawId: string,
  fetchImpl: typeof fetch = fetch,
  ctx?: ExecutionContext,
): Promise<Response> {
  const cors = checkMobileCors(request, env);
  if (!cors.allowed) {
    logMobileEvent("warn", {
      event: "mobile_cors_rejected",
      route: "/api/mobile/jobs/:id",
      method: request.method,
    });
    return jsonResponse({ error: "Origin not allowed." }, 403);
  }

  if (request.method === "OPTIONS") {
    return preflightResponse("GET, OPTIONS", cors.headers);
  }

  if (request.method !== "GET") {
    return jsonResponse({ error: "Method not allowed." }, 405, {
      Allow: "GET, OPTIONS",
      ...cors.headers,
    });
  }

  if (env.UPLOAD_ENABLED !== "true") {
    return jsonResponse(
      { error: "Online song upload is coming soon." },
      503,
      cors.headers,
    );
  }

  if (!env.MODAL_INGRESS_URL || !env.MODAL_API_SECRET || !env.RATE_LIMIT_KV) {
    return jsonResponse(
      { error: "Mobile generation backend is not configured yet." },
      503,
      cors.headers,
    );
  }

  if (!SAFE_JOB_ID_RE.test(rawId)) {
    return jsonResponse({ error: "Invalid job ID." }, 400, cors.headers);
  }

  const clientIp = request.headers.get("CF-Connecting-IP") || "";
  const pollQuota = await checkPollIpRate(env.RATE_LIMIT_KV, clientIp);
  if (!pollQuota.allowed) {
    return jsonResponse(
      { error: "Too many status requests. Please slow down." },
      429,
      {
        "Retry-After": String(pollQuota.retryAfterSec),
        ...cors.headers,
      },
    );
  }

  if (isCachedJobId(rawId)) {
    const cachedPayload = await resolveCachedJobPoll(env, rawId);
    if (!cachedPayload) {
      return jsonResponse(
        { error: "Cached chart job expired. Please upload again." },
        404,
        cors.headers,
      );
    }
    return jsonResponse(cachedPayload, 200, {
      ...cors.headers,
      "X-StepCOVNet-Cache": "HIT",
    });
  }

  const targetUrl = `${env.MODAL_INGRESS_URL.replace(/\/+$/, "")}/jobs/${encodeURIComponent(rawId)}`;

  let upstreamRes: Response;
  try {
    upstreamRes = await fetchImpl(targetUrl, {
      method: "GET",
      headers: {
        Authorization: `Bearer ${env.MODAL_API_SECRET}`,
      },
      redirect: "manual",
      signal: AbortSignal.timeout(POLL_UPSTREAM_TIMEOUT_MS),
    });
  } catch (err) {
    logMobileEvent("error", {
      event: "mobile_poll_upstream_error",
      route: "/api/mobile/jobs/:id",
      message: err instanceof Error ? err.message : String(err),
    });
    return jsonResponse(
      { error: "Generation service is temporarily unavailable." },
      502,
      cors.headers,
    );
  }

  const upstreamType = upstreamRes.headers.get("Content-Type") || "";
  if (upstreamType.includes("application/json")) {
    const payload = await upstreamRes.text();
    if (upstreamRes.ok && env.CHART_CACHE_KV) {
      await runBackgroundOrAwait(
        ctx,
        cacheCompletedJobResult(env, rawId, payload),
        "chart_cache_write_error",
      );
    }
    return new Response(payload, {
      status: upstreamRes.status,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        ...cors.headers,
        ...(env.CHART_CACHE_KV ? { "X-StepCOVNet-Cache": "MISS" } : {}),
      },
    });
  }

  logMobileEvent("warn", {
    event: "mobile_poll_upstream_non_json",
    route: "/api/mobile/jobs/:id",
    status: upstreamRes.status,
  });
  return jsonResponse(
    { error: "Generation service returned an unexpected response." },
    upstreamRes.ok ? 502 : upstreamRes.status,
    cors.headers,
  );
}
