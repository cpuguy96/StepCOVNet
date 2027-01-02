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
import {
  checkAndIncrementIpQuota,
  checkPollIpRate,
  MAX_AUDIO_BYTES,
  verifyTurnstileToken,
} from "../lib/rateLimit";
import type { JobPollEnv, JobsEnv } from "./jobs";

export const DESKTOP_TURNSTILE_ACTION = "desktop_generate";

const DIGITS_ONLY_RE = /^\d+$/;
const SAFE_JOB_ID_RE = /^[\w-]{4,128}$/;
const POST_UPSTREAM_TIMEOUT_MS = 30_000;
const POLL_UPSTREAM_TIMEOUT_MS = 15_000;

const ALLOWED_DESKTOP_CORS_HEADERS = [
  "Content-Type",
  "X-Audio-Filename",
  "X-Song-Title",
  "X-Turnstile-Token",
  "X-Client-Platform",
].join(", ");

interface CorsCheckResult {
  allowed: boolean;
  headers: Record<string, string>;
}

export function isLoopbackDesktopOrigin(origin: string): boolean {
  const trimmed = origin.trim();
  let hostPort: string;
  if (trimmed.startsWith("http://127.0.0.1")) {
    hostPort = trimmed.slice("http://127.0.0.1".length);
  } else if (trimmed.startsWith("http://localhost")) {
    hostPort = trimmed.slice("http://localhost".length);
  } else {
    return false;
  }
  if (hostPort === "") return true;
  if (!hostPort.startsWith(":")) return false;
  const port = hostPort.slice(1);
  if (
    port.length < 1 ||
    port.length > 5 ||
    port.startsWith("0") ||
    !DIGITS_ONLY_RE.test(port)
  ) {
    return false;
  }
  const portNum = Number.parseInt(port, 10);
  return portNum >= 1 && portNum <= 65535;
}

function checkDesktopCors(request: Request): CorsCheckResult {
  const origin = request.headers.get("Origin");
  if (origin === null) {
    // Native desktop Python backend requests have no browser Origin header.
    return { allowed: true, headers: {} };
  }
  const trimmed = origin.trim();
  if (!isLoopbackDesktopOrigin(trimmed)) {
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
      "Access-Control-Allow-Headers": ALLOWED_DESKTOP_CORS_HEADERS,
      "Access-Control-Max-Age": "86400",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
    },
  });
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

/**
 * POST /api/desktop/jobs
 * Online generation endpoint for StepCOVNet Desktop Studio.
 * Protected by Cloudflare Turnstile (solved on stepcov.net/desktop-verify)
 * plus per-IP/global KV rate limiting and a hard 25 MB upload cap.
 */
export async function handleDesktopJobCreate(
  request: Request,
  env: JobsEnv,
  ctx?: ExecutionContext,
): Promise<Response> {
  const cors = checkDesktopCors(request);
  if (request.method === "OPTIONS") {
    if (!cors.allowed) {
      return jsonResponse({ error: "Origin not allowed." }, 403);
    }
    return preflightResponse("POST, OPTIONS", cors.headers);
  }

  if (request.method !== "POST") {
    return jsonResponse({ error: "Method not allowed." }, 405, {
      ...cors.headers,
      Allow: "POST, OPTIONS",
    });
  }

  if (!cors.allowed) {
    return jsonResponse({ error: "Origin not allowed." }, 403);
  }

  if (env.UPLOAD_ENABLED !== "true") {
    return jsonResponse(
      { error: "Online generation is currently unavailable." },
      503,
      cors.headers,
    );
  }

  const configuredHostnames = (env.TURNSTILE_HOSTNAMES ?? "")
    .split(",")
    .map((h) => h.trim().toLowerCase())
    .filter(Boolean);

  const modalIngressUrl = env.MODAL_INGRESS_URL?.trim().replace(/\/+$/, "") || "";
  const modalApiSecret = env.MODAL_API_SECRET?.trim() || "";
  const turnstileSecretKey = env.TURNSTILE_SECRET_KEY?.trim() || "";

  if (
    !modalIngressUrl ||
    !modalApiSecret ||
    !turnstileSecretKey ||
    configuredHostnames.length === 0 ||
    !env.RATE_LIMIT_KV
  ) {
    return jsonResponse(
      { error: "Online generation backend is not configured yet." },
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
        {
          error:
            "Audio file exceeds 25 MB online limit. Switch to Offline mode for unlimited file sizes.",
        },
        413,
        cors.headers,
      );
    }
    declaredContentLength = contentLength;
  }

  if (!request.body) {
    return jsonResponse({ error: "Missing audio payload." }, 400, cors.headers);
  }

  const clientIp = request.headers.get("CF-Connecting-IP") || "";
  const turnstileToken = request.headers.get("X-Turnstile-Token") || "";
  const expectedHostnames = new Set(configuredHostnames);

  const turnstileOk = await verifyTurnstileToken(
    turnstileSecretKey,
    turnstileToken,
    clientIp,
    fetch,
    {
      expectedAction: DESKTOP_TURNSTILE_ACTION,
      expectedHostnames,
    },
  );
  if (!turnstileOk) {
    return jsonResponse(
      { error: "Verification failed. Please retry." },
      403,
      cors.headers,
    );
  }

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
          {
            error:
              "Audio file exceeds 25 MB online limit. Switch to Offline mode for unlimited file sizes.",
          },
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
              ...cors.headers,
              "Retry-After": String(pollQuota.retryAfterSec),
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
        ? "Today's free online capacity is full and resets at midnight UTC. Switch to Offline mode in Models for unlimited local generation."
        : "Online generation quota reached. Switch to Offline mode in Models for unlimited local generation.";
    return jsonResponse(
      {
        error: errorMsg,
        retry_after_sec: quota.retryAfterSec,
      },
      429,
      {
        ...cors.headers,
        "Retry-After": String(quota.retryAfterSec),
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
    upstreamRes = await fetch(targetUrl, {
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
        {
          error:
            "Audio file exceeds 25 MB online limit. Switch to Offline mode for unlimited file sizes.",
        },
        413,
        cors.headers,
      );
    }
    return jsonResponse(
      { error: "Online generation service is temporarily unavailable." },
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
        ...cors.headers,
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        ...(env.CHART_CACHE_KV ? { "X-StepCOVNet-Cache": "MISS" } : {}),
      },
    });
  }

  await upstreamRes.body?.cancel().catch(() => {});
  return jsonResponse(
    {
      error:
        upstreamRes.ok || isRedirect || upstreamRes.status >= 500
          ? "Online generation service returned an unexpected error."
          : `Request failed (${upstreamRes.status}).`,
    },
    upstreamRes.ok || isRedirect ? 502 : upstreamRes.status,
    cors.headers,
  );
}

/**
 * GET /api/desktop/jobs/:id
 * Polls Modal CPU ingress for async job status and completed `.sm` payload.
 */
export async function handleDesktopJobPoll(
  request: Request,
  env: JobPollEnv,
  rawId: string,
  ctx?: ExecutionContext,
): Promise<Response> {
  const cors = checkDesktopCors(request);
  if (request.method === "OPTIONS") {
    if (!cors.allowed) {
      return jsonResponse({ error: "Origin not allowed." }, 403);
    }
    return preflightResponse("GET, OPTIONS", cors.headers);
  }

  if (request.method !== "GET") {
    return jsonResponse({ error: "Method not allowed." }, 405, {
      ...cors.headers,
      Allow: "GET, OPTIONS",
    });
  }

  if (!cors.allowed) {
    return jsonResponse({ error: "Origin not allowed." }, 403);
  }

  if (env.UPLOAD_ENABLED !== "true") {
    return jsonResponse(
      { error: "Online generation is currently unavailable." },
      503,
      cors.headers,
    );
  }

  const modalIngressUrl = env.MODAL_INGRESS_URL?.trim().replace(/\/+$/, "") || "";
  const modalApiSecret = env.MODAL_API_SECRET?.trim() || "";
  if (!modalIngressUrl || !modalApiSecret || !env.RATE_LIMIT_KV) {
    return jsonResponse(
      { error: "Online generation backend is not configured yet." },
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
        ...cors.headers,
        "Retry-After": String(pollQuota.retryAfterSec),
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
    upstreamRes = await fetch(targetUrl, {
      method: "GET",
      headers: {
        Authorization: `Bearer ${modalApiSecret}`,
      },
      redirect: "manual",
      signal: AbortSignal.timeout(POLL_UPSTREAM_TIMEOUT_MS),
    });
  } catch {
    return jsonResponse(
      { error: "Online generation service is temporarily unavailable." },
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
        ...cors.headers,
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        ...(env.CHART_CACHE_KV ? { "X-StepCOVNet-Cache": "MISS" } : {}),
      },
    });
  }

  await upstreamRes.body?.cancel().catch(() => {});
  return jsonResponse(
    { error: "Online generation service returned an unexpected response." },
    upstreamRes.ok || isRedirect ? 502 : upstreamRes.status,
    cors.headers,
  );
}
