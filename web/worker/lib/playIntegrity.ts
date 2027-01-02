export const PLAY_INTEGRITY_PACKAGE_NAME = "net.stepcov.app";
export const PLAY_INTEGRITY_SCOPE =
  "https://www.googleapis.com/auth/playintegrity";
export const GOOGLE_OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token";
export const PLAY_INTEGRITY_DECODE_URL = `https://playintegrity.googleapis.com/v1/${PLAY_INTEGRITY_PACKAGE_NAME}:decodeIntegrityToken`;

const TOKEN_EXPIRY_BUFFER_MS = 60_000;
const MAX_TOKEN_EXPIRES_IN_SEC = 86_400;
const MAX_INTEGRITY_TOKEN_LENGTH = 16_384;
const UPSTREAM_TIMEOUT_MS = 10_000;
const NONCE_BYTE_LENGTH = 32;

const textEncoder = new TextEncoder();

interface ServiceAccountCredentials {
  client_email: string;
  private_key: string;
}

interface CachedAccessToken {
  clientEmail: string;
  accessToken: string;
  expiresAtMs: number;
}

interface PlayIntegrityDecodeResponse {
  tokenPayloadExternal?: {
    requestDetails?: {
      requestPackageName?: unknown;
      nonce?: unknown;
    };
    appIntegrity?: {
      appRecognitionVerdict?: unknown;
    };
    deviceIntegrity?: {
      deviceRecognitionVerdict?: unknown;
    };
  };
}

export interface PlayIntegrityVerifyResult {
  ok: boolean;
  reason?: string;
  detail?: string;
}

/**
 * Normalize base64 / base64url nonce strings before comparison.
 * Google Play Integrity decodeIntegrityToken may return trailing "=" padding
 * or standard base64 alphabet characters for a 32-byte unpadded base64url
 * challenge issued by GET /api/mobile/challenge.
 */
export function normalizeBase64UrlNonce(raw: unknown): string {
  if (typeof raw !== "string") return "";
  return raw
    .trim()
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/={0,2}$/, "");
}

let cachedToken: CachedAccessToken | null = null;

export function clearPlayIntegrityTokenCache(): void {
  cachedToken = null;
}

export function bytesToBase64Url(bytes: Uint8Array): string {
  let binary = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const chunk = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...chunk);
  }
  return btoa(binary)
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");
}

function stringToBase64Url(input: string): string {
  return bytesToBase64Url(textEncoder.encode(input));
}

export function generateMobileNonce(): string {
  const bytes = new Uint8Array(NONCE_BYTE_LENGTH);
  crypto.getRandomValues(bytes);
  return bytesToBase64Url(bytes);
}

/**
 * Constant-time string comparison using SHA-256 digests so comparison length
 * and timing do not leak secret bytes or length.
 */
export async function constantTimeEqual(a: string, b: string): Promise<boolean> {
  const [digestA, digestB] = await Promise.all([
    crypto.subtle.digest("SHA-256", textEncoder.encode(a)),
    crypto.subtle.digest("SHA-256", textEncoder.encode(b)),
  ]);
  const subtle = crypto.subtle as SubtleCrypto & {
    timingSafeEqual?: (
      a: ArrayBuffer | ArrayBufferView,
      b: ArrayBuffer | ArrayBufferView,
    ) => boolean;
  };
  if (typeof subtle.timingSafeEqual === "function") {
    return subtle.timingSafeEqual(digestA, digestB);
  }
  const bytesA = new Uint8Array(digestA);
  const bytesB = new Uint8Array(digestB);
  if (bytesA.length !== bytesB.length) return false;
  let diff = 0;
  for (let i = 0; i < bytesA.length; i++) {
    diff |= bytesA[i] ^ bytesB[i];
  }
  return diff === 0;
}

function parseServiceAccount(rawJson: string): ServiceAccountCredentials | null {
  try {
    const parsed = JSON.parse(rawJson) as Record<string, unknown> | null;
    if (
      !parsed ||
      typeof parsed !== "object" ||
      Array.isArray(parsed) ||
      typeof parsed.client_email !== "string" ||
      !parsed.client_email.trim() ||
      typeof parsed.private_key !== "string" ||
      !parsed.private_key.includes("BEGIN PRIVATE KEY") ||
      !parsed.private_key.includes("END PRIVATE KEY")
    ) {
      return null;
    }
    return {
      client_email: parsed.client_email.trim(),
      private_key: parsed.private_key,
    };
  } catch {
    return null;
  }
}

function pemToDerBytes(pem: string): ArrayBuffer {
  const base64Body = pem
    .replace(/-----BEGIN PRIVATE KEY-----/g, "")
    .replace(/-----END PRIVATE KEY-----/g, "")
    .replace(/\s+/g, "");
  const binary = atob(base64Body);
  const buffer = new ArrayBuffer(binary.length);
  const view = new Uint8Array(buffer);
  for (let i = 0; i < binary.length; i++) {
    view[i] = binary.charCodeAt(i);
  }
  return buffer;
}

async function signServiceAccountJwt(
  sa: ServiceAccountCredentials,
  nowSec: number,
): Promise<string> {
  const header = stringToBase64Url(JSON.stringify({ alg: "RS256", typ: "JWT" }));
  const claims = stringToBase64Url(
    JSON.stringify({
      iss: sa.client_email,
      scope: PLAY_INTEGRITY_SCOPE,
      aud: GOOGLE_OAUTH_TOKEN_URL,
      iat: nowSec,
      exp: nowSec + 3600,
    }),
  );
  const signingInput = `${header}.${claims}`;

  const keyDer = pemToDerBytes(sa.private_key);
  const privateKey = await crypto.subtle.importKey(
    "pkcs8",
    keyDer,
    { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const signature = await crypto.subtle.sign(
    "RSASSA-PKCS1-v1_5",
    privateKey,
    textEncoder.encode(signingInput),
  );
  return `${signingInput}.${bytesToBase64Url(new Uint8Array(signature))}`;
}

async function getGoogleAccessToken(
  sa: ServiceAccountCredentials,
  fetchImpl: typeof fetch,
  nowMs: number,
): Promise<string | null> {
  if (
    cachedToken &&
    cachedToken.clientEmail === sa.client_email &&
    cachedToken.expiresAtMs - TOKEN_EXPIRY_BUFFER_MS > nowMs
  ) {
    return cachedToken.accessToken;
  }

  const nowSec = Math.floor(nowMs / 1000);
  const assertion = await signServiceAccountJwt(sa, nowSec);

  const form = new URLSearchParams();
  form.set("grant_type", "urn:ietf:params:oauth:grant-type:jwt-bearer");
  form.set("assertion", assertion);

  const res = await fetchImpl(GOOGLE_OAUTH_TOKEN_URL, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: form.toString(),
    signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
  });
  if (!res.ok) {
    await res.body?.cancel().catch(() => {});
    return null;
  }

  const data = (await res.json()) as {
    access_token?: unknown;
    expires_in?: unknown;
  } | null;
  if (
    !data ||
    typeof data !== "object" ||
    Array.isArray(data) ||
    typeof data.access_token !== "string"
  ) {
    return null;
  }
  const accessToken = data.access_token.trim();
  if (!accessToken) {
    return null;
  }
  const expiresInSec =
    typeof data.expires_in === "number" &&
    Number.isFinite(data.expires_in) &&
    data.expires_in > 0
      ? Math.min(data.expires_in, MAX_TOKEN_EXPIRES_IN_SEC)
      : 3600;

  cachedToken = {
    clientEmail: sa.client_email,
    accessToken,
    expiresAtMs: nowMs + expiresInSec * 1000,
  };
  return cachedToken.accessToken;
}

export async function verifyPlayIntegrityToken(
  serviceAccountJson: string | undefined,
  integrityToken: string,
  expectedNonce: string,
  fetchImpl: typeof fetch = fetch,
  nowMs = Date.now(),
): Promise<PlayIntegrityVerifyResult> {
  const trimmedSa = serviceAccountJson?.trim() || "";
  if (!trimmedSa) {
    return { ok: false, reason: "play_integrity_unconfigured" };
  }
  const trimmedToken = integrityToken.trim();
  if (!trimmedToken || trimmedToken.length > MAX_INTEGRITY_TOKEN_LENGTH) {
    return { ok: false, reason: "invalid_integrity_token" };
  }
  const trimmedNonce = expectedNonce.trim();
  if (!trimmedNonce) {
    return { ok: false, reason: "missing_nonce" };
  }

  const sa = parseServiceAccount(trimmedSa);
  if (!sa) {
    return { ok: false, reason: "invalid_service_account" };
  }

  let accessToken: string | null;
  try {
    accessToken = await getGoogleAccessToken(sa, fetchImpl, nowMs);
  } catch {
    return { ok: false, reason: "oauth_exchange_error" };
  }
  if (!accessToken) {
    return { ok: false, reason: "oauth_exchange_failed" };
  }

  let decodeRes: Response;
  try {
    decodeRes = await fetchImpl(PLAY_INTEGRITY_DECODE_URL, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${accessToken}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ integrity_token: trimmedToken }),
      signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
    });
  } catch {
    return { ok: false, reason: "play_integrity_network_error" };
  }

  if (decodeRes.status === 401 && cachedToken?.clientEmail === sa.client_email) {
    cachedToken = null;
  }
  if (!decodeRes.ok) {
    await decodeRes.body?.cancel().catch(() => {});
    return { ok: false, reason: `play_integrity_http_${decodeRes.status}` };
  }

  let body: PlayIntegrityDecodeResponse | null;
  try {
    body = (await decodeRes.json()) as PlayIntegrityDecodeResponse | null;
  } catch {
    return { ok: false, reason: "play_integrity_invalid_json" };
  }

  const payload =
    body && typeof body === "object" && !Array.isArray(body)
      ? body.tokenPayloadExternal
      : undefined;
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    return { ok: false, reason: "missing_token_payload" };
  }

  const returnedPkg = payload.requestDetails?.requestPackageName;
  if (returnedPkg !== PLAY_INTEGRITY_PACKAGE_NAME) {
    return {
      ok: false,
      reason: "package_name_mismatch",
      detail:
        typeof returnedPkg === "string"
          ? returnedPkg.slice(0, 64)
          : "missing",
    };
  }
  const returnedNonce = normalizeBase64UrlNonce(payload.requestDetails?.nonce);
  const expectedNormalized = normalizeBase64UrlNonce(trimmedNonce);
  if (
    !returnedNonce ||
    !expectedNormalized ||
    !(await constantTimeEqual(returnedNonce, expectedNormalized))
  ) {
    return {
      ok: false,
      reason: "nonce_mismatch",
      detail: `returned_len=${returnedNonce.length},expected_len=${expectedNormalized.length}`,
    };
  }
  const appVerdict = payload.appIntegrity?.appRecognitionVerdict;
  if (appVerdict !== "PLAY_RECOGNIZED") {
    return {
      ok: false,
      reason: "app_not_recognized",
      detail:
        typeof appVerdict === "string" ? appVerdict.slice(0, 64) : "missing",
    };
  }
  const deviceVerdicts = payload.deviceIntegrity?.deviceRecognitionVerdict;
  if (
    !Array.isArray(deviceVerdicts) ||
    !deviceVerdicts.includes("MEETS_DEVICE_INTEGRITY")
  ) {
    return {
      ok: false,
      reason: "device_integrity_failed",
      detail: Array.isArray(deviceVerdicts)
        ? deviceVerdicts
            .filter((v): v is string => typeof v === "string")
            .slice(0, 8)
            .map((v) => v.slice(0, 64))
            .join(",") || "empty"
        : "missing",
    };
  }

  return { ok: true };
}
