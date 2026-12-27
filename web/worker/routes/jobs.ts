import {
  checkAndIncrementIpQuota,
  checkPollIpRate,
  MAX_AUDIO_BYTES,
  verifyTurnstileToken,
} from "../lib/rateLimit";

export interface JobPollEnv {
  UPLOAD_ENABLED?: string;
  RATE_LIMIT_KV?: KVNamespace;
  MODAL_INGRESS_URL?: string;
  MODAL_API_SECRET?: string;
}

export interface JobsEnv extends JobPollEnv {
  TURNSTILE_SECRET_KEY?: string;
  TURNSTILE_HOSTNAMES?: string;
}

const TURNSTILE_EXPECTED_ACTION = "generate_chart";

const DIGITS_ONLY_RE = /^\d+$/;
const SAFE_JOB_ID_RE = /^[a-zA-Z0-9_-]{4,128}$/;
const POST_UPSTREAM_TIMEOUT_MS = 30_000;
const POLL_UPSTREAM_TIMEOUT_MS = 15_000;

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

function isSameOrigin(request: Request): boolean {
  const origin = request.headers.get("Origin");
  if (!origin) return true;
  try {
    return new URL(origin).origin === new URL(request.url).origin;
  } catch {
    return false;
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

/**
 * POST /api/jobs
 * Fails closed unless UPLOAD_ENABLED === "true" and Turnstile + KV rate
 * limiting + Modal credentials are configured, then streams `request.body`
 * with a hard 25 MB byte cap to Modal CPU ingress.
 */
export async function handleJobCreate(
  request: Request,
  env: JobsEnv,
): Promise<Response> {
  if (request.method !== "POST") {
    return jsonResponse({ error: "Method not allowed." }, 405, {
      Allow: "POST",
    });
  }

  if (env.UPLOAD_ENABLED !== "true") {
    return jsonResponse({ error: "Online song upload is coming soon." }, 503);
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
      { error: "Live generation backend is not configured yet." },
      503,
    );
  }

  if (!isSameOrigin(request)) {
    return jsonResponse(
      { error: "Cross-origin uploads are not allowed." },
      403,
    );
  }

  const contentLengthHeader = request.headers.get("Content-Length");
  if (contentLengthHeader !== null) {
    const trimmed = contentLengthHeader.trim();
    if (!DIGITS_ONLY_RE.test(trimmed)) {
      return jsonResponse({ error: "Invalid Content-Length header." }, 400);
    }
    const contentLength = Number.parseInt(trimmed, 10);
    if (!Number.isFinite(contentLength) || contentLength <= 0) {
      return jsonResponse({ error: "Invalid Content-Length header." }, 400);
    }
    if (contentLength > MAX_AUDIO_BYTES) {
      return jsonResponse({ error: "Audio file exceeds 25 MB limit." }, 413);
    }
  }

  if (!request.body) {
    return jsonResponse({ error: "Missing audio payload." }, 400);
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
      expectedAction: TURNSTILE_EXPECTED_ACTION,
      expectedHostnames,
    },
  );
  if (!turnstileOk) {
    return jsonResponse(
      { error: "Bot verification failed. Please retry." },
      403,
    );
  }

  const quota = await checkAndIncrementIpQuota(env.RATE_LIMIT_KV, clientIp);
  if (!quota.allowed) {
    const errorMsg =
      quota.reason === "global_daily"
        ? "Today's free online generation capacity is full and resets at midnight UTC. Download the free offline app or use Google Colab for unlimited charts."
        : "Online generation quota reached. Download the free offline app or use Google Colab for unlimited charts.";
    return jsonResponse(
      {
        error: errorMsg,
        retry_after_sec: quota.retryAfterSec,
      },
      429,
      { "Retry-After": String(quota.retryAfterSec) },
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
      // Required by Fetch spec for ReadableStream request bodies in Node/Workers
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
      return jsonResponse({ error: "Audio file exceeds 25 MB limit." }, 413);
    }
    return jsonResponse(
      { error: "Generation service is temporarily unavailable." },
      502,
    );
  }

  const upstreamType = upstreamRes.headers.get("Content-Type") || "";
  if (upstreamType.includes("application/json")) {
    const payload = await upstreamRes.text();
    return new Response(payload, {
      status: upstreamRes.status,
      headers: {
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
          ? "Generation service returned an unexpected error."
          : `Request failed (${upstreamRes.status}).`,
    },
    upstreamRes.ok ? 502 : upstreamRes.status,
  );
}

/**
 * GET /api/jobs/:id
 * Polls Modal CPU ingress for async job status and finished `.sm` payload.
 */
export async function handleJobPoll(
  request: Request,
  env: JobPollEnv,
  rawId: string,
): Promise<Response> {
  if (request.method !== "GET") {
    return jsonResponse({ error: "Method not allowed." }, 405, {
      Allow: "GET",
    });
  }

  if (env.UPLOAD_ENABLED !== "true") {
    return jsonResponse({ error: "Online song upload is coming soon." }, 503);
  }

  if (!env.MODAL_INGRESS_URL || !env.MODAL_API_SECRET || !env.RATE_LIMIT_KV) {
    return jsonResponse(
      { error: "Live generation backend is not configured yet." },
      503,
    );
  }

  if (!SAFE_JOB_ID_RE.test(rawId)) {
    return jsonResponse({ error: "Invalid job ID." }, 400);
  }

  const clientIp = request.headers.get("CF-Connecting-IP") || "";
  const pollQuota = await checkPollIpRate(env.RATE_LIMIT_KV, clientIp);
  if (!pollQuota.allowed) {
    return jsonResponse(
      { error: "Too many status requests. Please slow down." },
      429,
      { "Retry-After": String(pollQuota.retryAfterSec) },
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
      { error: "Generation service is temporarily unavailable." },
      502,
    );
  }

  const upstreamType = upstreamRes.headers.get("Content-Type") || "";
  if (upstreamType.includes("application/json")) {
    const payload = await upstreamRes.text();
    return new Response(payload, {
      status: upstreamRes.status,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
      },
    });
  }

  return jsonResponse(
    { error: "Generation service returned an unexpected response." },
    upstreamRes.ok ? 502 : upstreamRes.status,
  );
}
