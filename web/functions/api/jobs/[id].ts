import { checkPollIpRate } from "../../_lib/rateLimit";

export interface JobPollEnv {
  UPLOAD_ENABLED?: string;
  RATE_LIMIT_KV?: KVNamespace;
  MODAL_INGRESS_URL?: string;
  MODAL_API_SECRET?: string;
}

const SAFE_JOB_ID_RE = /^[a-zA-Z0-9_-]{4,128}$/;
const UPSTREAM_TIMEOUT_MS = 15_000;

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

/**
 * GET /api/jobs/:id
 * Polls Modal CPU ingress for async job status and finished `.sm` payload.
 */
export const onRequestGet: PagesFunction<JobPollEnv> = async (context) => {
  const { request, env, params } = context;

  if (env.UPLOAD_ENABLED !== "true") {
    return jsonResponse({ error: "Online song upload is coming soon." }, 503);
  }

  if (!env.MODAL_INGRESS_URL || !env.MODAL_API_SECRET || !env.RATE_LIMIT_KV) {
    return jsonResponse(
      { error: "Live generation backend is not configured yet." },
      503,
    );
  }

  const rawId = Array.isArray(params.id)
    ? params.id[0]
    : String(params.id || "");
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
      signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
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
};

export const onRequest: PagesFunction<JobPollEnv> = async () =>
  jsonResponse({ error: "Method not allowed." }, 405, { Allow: "GET" });
