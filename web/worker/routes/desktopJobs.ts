import {
  checkAndIncrementIpQuota,
  checkPollIpRate,
  MAX_AUDIO_BYTES,
  verifyTurnstileToken,
} from "../lib/rateLimit";
import type { JobPollEnv, JobsEnv } from "./jobs";

export const DESKTOP_TURNSTILE_ACTION = "desktop_generate";

const DIGITS_ONLY_RE = /^\d+$/;
const SAFE_JOB_ID_RE = /^[a-zA-Z0-9_-]{4,128}$/;
const LOOPBACK_ORIGIN_RE = /^http:\/\/(?:127\.0\.0\.1|localhost)(?::\d{1,5})?$/;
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
  return LOOPBACK_ORIGIN_RE.test(origin.trim());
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

  if (
    !env.MODAL_INGRESS_URL ||
    !env.MODAL_API_SECRET ||
    !env.TURNSTILE_SECRET_KEY ||
    configuredHostnames.length === 0 ||
    !env.RATE_LIMIT_KV
  ) {
    return jsonResponse(
      { error: "Online generation backend is not configured yet." },
      503,
      cors.headers,
    );
  }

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
  }

  if (!request.body) {
    return jsonResponse({ error: "Missing audio payload." }, 400, cors.headers);
  }

  const clientIp = request.headers.get("CF-Connecting-IP") || "";
  const turnstileToken = request.headers.get("X-Turnstile-Token") || "";
  const expectedHostnames = new Set(configuredHostnames);

  const turnstileOk = await verifyTurnstileToken(
    env.TURNSTILE_SECRET_KEY,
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

  const targetUrl = `${env.MODAL_INGRESS_URL.replace(/\/+$/, "")}/jobs`;
  const upstreamHeaders = new Headers();
  upstreamHeaders.set("Authorization", `Bearer ${env.MODAL_API_SECRET}`);
  upstreamHeaders.set(
    "Content-Type",
    request.headers.get("Content-Type") || "application/octet-stream",
  );
  const filename = request.headers.get("X-Audio-Filename");
  if (filename) upstreamHeaders.set("X-Audio-Filename", filename);
  const songTitle = request.headers.get("X-Song-Title");
  if (songTitle) upstreamHeaders.set("X-Song-Title", songTitle);

  let limitExceeded = false;
  const boundedBody = createByteLimitedStream(
    request.body,
    MAX_AUDIO_BYTES,
    () => {
      limitExceeded = true;
    },
  );

  let upstreamRes: Response;
  try {
    upstreamRes = await fetch(targetUrl, {
      method: "POST",
      headers: upstreamHeaders,
      body: boundedBody,
      redirect: "manual",
      signal: AbortSignal.timeout(POST_UPSTREAM_TIMEOUT_MS),
      ...({ duplex: "half" } as Record<string, unknown>),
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

  const upstreamType = upstreamRes.headers.get("Content-Type") || "";
  if (upstreamType.includes("application/json")) {
    const payload = await upstreamRes.text();
    return new Response(payload, {
      status: upstreamRes.status,
      headers: {
        ...cors.headers,
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
      },
    });
  }

  return jsonResponse(
    {
      error:
        upstreamRes.status >= 500
          ? "Online generation service returned an unexpected error."
          : `Request failed (${upstreamRes.status}).`,
    },
    upstreamRes.ok ? 502 : upstreamRes.status,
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

  if (!env.MODAL_INGRESS_URL || !env.MODAL_API_SECRET || !env.RATE_LIMIT_KV) {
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

  const targetUrl = `${env.MODAL_INGRESS_URL.replace(/\/+$/, "")}/jobs/${encodeURIComponent(rawId)}`;

  let upstreamRes: Response;
  try {
    upstreamRes = await fetch(targetUrl, {
      method: "GET",
      headers: {
        Authorization: `Bearer ${env.MODAL_API_SECRET}`,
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

  const upstreamType = upstreamRes.headers.get("Content-Type") || "";
  if (upstreamType.includes("application/json")) {
    const payload = await upstreamRes.text();
    return new Response(payload, {
      status: upstreamRes.status,
      headers: {
        ...cors.headers,
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
      },
    });
  }

  return jsonResponse(
    { error: "Online generation service returned an unexpected response." },
    upstreamRes.ok ? 502 : upstreamRes.status,
    cors.headers,
  );
}
