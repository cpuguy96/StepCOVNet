import {
  cacheCompletedJobResult,
  createCachedJobToken,
  decodeRequestedTitle,
  isCachedJobId,
  lookupCachedChart,
  readAudioForCacheLookup,
  recordPendingJobHash,
  resolveCachedJobPoll,
  runBackgroundOrAwait,
} from "../lib/chartCache";
import { generateMobileNonce } from "../lib/playIntegrity";
import {
  checkAndIncrementIpQuota,
  checkPollIpRate,
  MAX_AUDIO_BYTES,
} from "../lib/rateLimit";
import {
  ALLOWED_MOBILE_DEV_ORIGINS,
  ALLOWED_MOBILE_ORIGINS,
  authenticateMobileRequest,
  checkMobileCors,
  createByteLimitedStream,
  jsonResponse,
  logMobileEvent,
  MOBILE_NONCE_PREFIX,
  MOBILE_NONCE_TTL_SEC,
  type MobileJobsEnv,
  preflightResponse,
} from "./mobileAuth";

export {
  ALLOWED_MOBILE_DEV_ORIGINS,
  ALLOWED_MOBILE_ORIGINS,
  MOBILE_NONCE_TTL_SEC,
  type MobileJobsEnv,
};

const DIGITS_ONLY_RE = /^\d+$/;
const SAFE_JOB_ID_RE = /^[\w-]{4,128}$/;
const POST_UPSTREAM_TIMEOUT_MS = 30_000;
const POLL_UPSTREAM_TIMEOUT_MS = 15_000;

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

  const modalIngressUrl = env.MODAL_INGRESS_URL?.trim().replace(/\/+$/, "") || "";
  const modalApiSecret = env.MODAL_API_SECRET?.trim() || "";
  const hasMobileAuth = Boolean(
    env.GOOGLE_PLAY_INTEGRITY_SA_JSON?.trim() || env.MOBILE_DEV_SECRET?.trim(),
  );
  if (
    !modalIngressUrl ||
    !modalApiSecret ||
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

    if (bufferedAudio !== null && bufferedAudio.byteLength === 0) {
      return jsonResponse(
        { error: "Missing audio payload." },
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

  const targetUrl = `${modalIngressUrl}/jobs`;
  const upstreamHeaders = new Headers();
  upstreamHeaders.set("Authorization", `Bearer ${modalApiSecret}`);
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

  const isRedirect = upstreamRes.status >= 300 && upstreamRes.status < 400;
  const upstreamType = (upstreamRes.headers.get("Content-Type") || "").toLowerCase();
  if (!isRedirect && upstreamType.includes("application/json")) {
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

  await upstreamRes.body?.cancel().catch(() => {});
  logMobileEvent("warn", {
    event: "mobile_upstream_non_json",
    route: "/api/mobile/jobs",
    status: upstreamRes.status,
  });
  return jsonResponse(
    {
      error:
        upstreamRes.ok || isRedirect || upstreamRes.status >= 500
          ? "Generation service returned an unexpected error."
          : `Request failed (${upstreamRes.status}).`,
    },
    upstreamRes.ok || isRedirect ? 502 : upstreamRes.status,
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

  const modalIngressUrl = env.MODAL_INGRESS_URL?.trim().replace(/\/+$/, "") || "";
  const modalApiSecret = env.MODAL_API_SECRET?.trim() || "";
  if (!modalIngressUrl || !modalApiSecret || !env.RATE_LIMIT_KV) {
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

  const targetUrl = `${modalIngressUrl}/jobs/${encodeURIComponent(rawId)}`;

  let upstreamRes: Response;
  try {
    upstreamRes = await fetchImpl(targetUrl, {
      method: "GET",
      headers: {
        Authorization: `Bearer ${modalApiSecret}`,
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

  const isRedirect = upstreamRes.status >= 300 && upstreamRes.status < 400;
  const upstreamType = (upstreamRes.headers.get("Content-Type") || "").toLowerCase();
  if (!isRedirect && upstreamType.includes("application/json")) {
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

  await upstreamRes.body?.cancel().catch(() => {});
  logMobileEvent("warn", {
    event: "mobile_poll_upstream_non_json",
    route: "/api/mobile/jobs/:id",
    status: upstreamRes.status,
  });
  return jsonResponse(
    { error: "Generation service returned an unexpected response." },
    upstreamRes.ok || isRedirect ? 502 : upstreamRes.status,
    cors.headers,
  );
}
