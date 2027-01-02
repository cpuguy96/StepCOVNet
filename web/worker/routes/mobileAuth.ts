import type { ChartCacheEnv } from "../lib/chartCache";
import {
  constantTimeEqual,
  verifyPlayIntegrityToken,
} from "../lib/playIntegrity";

export interface MobileJobsEnv extends ChartCacheEnv {
  UPLOAD_ENABLED?: string;
  RATE_LIMIT_KV?: KVNamespace;
  MODAL_INGRESS_URL?: string;
  MODAL_API_SECRET?: string;
  GOOGLE_PLAY_INTEGRITY_SA_JSON?: string;
  MOBILE_DEV_SECRET?: string;
}

export const MOBILE_NONCE_TTL_SEC = 300;
export const MOBILE_NONCE_PREFIX = "mob:nonce:";
const SAFE_NONCE_RE = /^[\w-]{16,128}$/;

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

export interface CorsCheckResult {
  allowed: boolean;
  headers: Record<string, string>;
}

export function checkMobileCors(
  request: Request,
  env: MobileJobsEnv,
): CorsCheckResult {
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

export function jsonResponse(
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

export function preflightResponse(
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

export function logMobileEvent(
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

export function createByteLimitedStream(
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

export interface MobileAuthResult {
  ok: boolean;
  status?: 403 | 501;
  error?: string;
  method?: "dev_secret" | "play_integrity";
  reason?: string;
  detail?: string;
}

export async function authenticateMobileRequest(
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
