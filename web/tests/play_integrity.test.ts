import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import {
  clearPlayIntegrityTokenCache,
  constantTimeEqual,
  generateMobileNonce,
  GOOGLE_OAUTH_TOKEN_URL,
  normalizeBase64UrlNonce,
  PLAY_INTEGRITY_SCOPE,
  verifyPlayIntegrityToken,
} from "../worker/lib/playIntegrity";
import {
  base64UrlDecodeJson,
  base64UrlDecodeToBytes,
  createTestServiceAccount,
  makePlayIntegrityFetch,
} from "./_mobileWorkerFixtures";

let testServiceAccountJson = "";
let testPublicKey: CryptoKey;

beforeAll(async () => {
  const sa = await createTestServiceAccount();
  testServiceAccountJson = sa.serviceAccountJson;
  testPublicKey = sa.publicKey;
});

beforeEach(() => {
  clearPlayIntegrityTokenCache();
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("Play Integrity helper (worker/lib/playIntegrity.ts)", () => {
  it("compares secrets in constant time via SHA-256 digests", async () => {
    expect(await constantTimeEqual("abc-123", "abc-123")).toBe(true);
    expect(await constantTimeEqual("abc-123", "abc-124")).toBe(false);
    expect(await constantTimeEqual("short", "much-longer-secret")).toBe(false);
    expect(await constantTimeEqual("", "")).toBe(true);
  });

  it("generates cryptographically random 32-byte base64url nonces", () => {
    const n1 = generateMobileNonce();
    const n2 = generateMobileNonce();
    expect(n1).toMatch(/^[\w-]{43}$/);
    expect(n2).toMatch(/^[\w-]{43}$/);
    expect(n1).not.toBe(n2);
  });

  it("signs a valid RS256 JWT, exchanges OAuth token, caches until ~60s before expiry, and verifies verdicts", async () => {
    const mock = makePlayIntegrityFetch({ nonce: "valid-nonce-abcdef1234" });
    const t0 = 1_760_000_000_000;

    const first = await verifyPlayIntegrityToken(
      testServiceAccountJson,
      "integrity-tok-1",
      "valid-nonce-abcdef1234",
      mock.fetchMock,
      t0,
    );
    expect(first).toEqual({ ok: true });
    expect(mock.getStats().oauthCalls).toBe(1);
    expect(mock.getStats().decodeCalls).toBe(1);
    expect(mock.getStats().lastAccessToken).toBe("Bearer ya29.token-1");

    // Verify the RS256 JWT signature and claims against the real public key.
    const parts = mock.getStats().lastAssertion.split(".");
    expect(parts).toHaveLength(3);
    const header = base64UrlDecodeJson(parts[0]);
    const claims = base64UrlDecodeJson(parts[1]);
    expect(header).toEqual({ alg: "RS256", typ: "JWT" });
    expect(claims.iss).toBe("play-integrity-test@stepcov.iam.gserviceaccount.com");
    expect(claims.scope).toBe(PLAY_INTEGRITY_SCOPE);
    expect(claims.aud).toBe(GOOGLE_OAUTH_TOKEN_URL);
    expect(claims.exp).toBe(Number(claims.iat) + 3600);

    const sigOk = await crypto.subtle.verify(
      "RSASSA-PKCS1-v1_5",
      testPublicKey,
      base64UrlDecodeToBytes(parts[2]),
      new TextEncoder().encode(`${parts[0]}.${parts[1]}`),
    );
    expect(sigOk).toBe(true);

    // Still cached before expiry - 60s
    const second = await verifyPlayIntegrityToken(
      testServiceAccountJson,
      "integrity-tok-2",
      "valid-nonce-abcdef1234",
      mock.fetchMock,
      t0 + 3_539_000,
    );
    expect(second).toEqual({ ok: true });
    expect(mock.getStats().oauthCalls).toBe(1);
    expect(mock.getStats().decodeCalls).toBe(2);

    // Within 60s of expiry triggers refresh
    const third = await verifyPlayIntegrityToken(
      testServiceAccountJson,
      "integrity-tok-3",
      "valid-nonce-abcdef1234",
      mock.fetchMock,
      t0 + 3_541_000,
    );
    expect(third).toEqual({ ok: true });
    expect(mock.getStats().oauthCalls).toBe(2);
    expect(mock.getStats().decodeCalls).toBe(3);
  });

  it("invalidates cached OAuth token when Play Integrity returns 401", async () => {
    const mock401 = makePlayIntegrityFetch({ decodeStatus: 401 });
    const res1 = await verifyPlayIntegrityToken(
      testServiceAccountJson,
      "tok",
      "nonce-123456789012",
      mock401.fetchMock,
      1_760_000_000_000,
    );
    expect(res1).toEqual({ ok: false, reason: "play_integrity_http_401" });
    expect(mock401.getStats().oauthCalls).toBe(1);

    const res2 = await verifyPlayIntegrityToken(
      testServiceAccountJson,
      "tok",
      "nonce-123456789012",
      mock401.fetchMock,
      1_760_000_005_000,
    );
    expect(res2).toEqual({ ok: false, reason: "play_integrity_http_401" });
    expect(mock401.getStats().oauthCalls).toBe(2);
  });

  it("normalizes padded and standard base64 nonces from Play Integrity decode responses", async () => {
    expect(normalizeBase64UrlNonce("abc+def/ghi==")).toBe("abc-def_ghi");
    expect(normalizeBase64UrlNonce("  Q7Kcw2cOdaHLhlpH5u2eeCayLC12AfGT7FFIK0Uja54=  ")).toBe(
      "Q7Kcw2cOdaHLhlpH5u2eeCayLC12AfGT7FFIK0Uja54",
    );
    expect(normalizeBase64UrlNonce(null)).toBe("");
    expect(normalizeBase64UrlNonce(123)).toBe("");

    // Exact real-world failure mode: 32-byte unpadded base64url challenge (43 chars)
    // returned by Google decodeIntegrityToken with trailing "=" padding (44 chars).
    const unpadded32 = "Q7Kcw2cOdaHLhlpH5u2eeCayLC12AfGT7FFIK0Uja54";
    const paddedMock = makePlayIntegrityFetch({ nonce: `${unpadded32}=` });
    expect(
      await verifyPlayIntegrityToken(
        testServiceAccountJson,
        "tok-padded",
        unpadded32,
        paddedMock.fetchMock,
      ),
    ).toEqual({ ok: true });

    // Also accepts standard base64 alphabet (+, /) with trailing "=" padding
    const urlSafe = "ab-cd_ef1234567890-1234_5678901234567890123";
    const standardPadded = "ab+cd/ef1234567890+1234/5678901234567890123=";
    const stdMock = makePlayIntegrityFetch({ nonce: standardPadded });
    expect(
      await verifyPlayIntegrityToken(
        testServiceAccountJson,
        "tok-standard",
        urlSafe,
        stdMock.fetchMock,
      ),
    ).toEqual({ ok: true });

    // Rejects empty/whitespace returned nonce
    const emptyNonceMock = makePlayIntegrityFetch({ nonce: "   " });
    expect(
      await verifyPlayIntegrityToken(
        testServiceAccountJson,
        "tok-empty",
        unpadded32,
        emptyNonceMock.fetchMock,
      ),
    ).toEqual({
      ok: false,
      reason: "nonce_mismatch",
      detail: "returned_len=0,expected_len=43",
    });
  });

  it("rejects mismatched package name, nonce, app verdict, device verdict, and malformed configs", async () => {
    const badPkg = makePlayIntegrityFetch({
      packageName: "com.evil.clone",
      nonce: "expected-nonce-123456",
    });
    expect(
      await verifyPlayIntegrityToken(
        testServiceAccountJson,
        "tok",
        "expected-nonce-123456",
        badPkg.fetchMock,
      ),
    ).toEqual({
      ok: false,
      reason: "package_name_mismatch",
      detail: "com.evil.clone",
    });

    const badNonce = makePlayIntegrityFetch({ nonce: "other-nonce-999999" });
    expect(
      await verifyPlayIntegrityToken(
        testServiceAccountJson,
        "tok",
        "expected-nonce-123456",
        badNonce.fetchMock,
      ),
    ).toEqual({
      ok: false,
      reason: "nonce_mismatch",
      detail: "returned_len=18,expected_len=21",
    });

    const badApp = makePlayIntegrityFetch({
      nonce: "expected-nonce-123456",
      appVerdict: "UNRECOGNIZED_VERSION",
    });
    expect(
      await verifyPlayIntegrityToken(
        testServiceAccountJson,
        "tok",
        "expected-nonce-123456",
        badApp.fetchMock,
      ),
    ).toEqual({
      ok: false,
      reason: "app_not_recognized",
      detail: "UNRECOGNIZED_VERSION",
    });

    const badDevice = makePlayIntegrityFetch({
      nonce: "expected-nonce-123456",
      deviceVerdicts: ["MEETS_BASIC_INTEGRITY"],
    });
    expect(
      await verifyPlayIntegrityToken(
        testServiceAccountJson,
        "tok",
        "expected-nonce-123456",
        badDevice.fetchMock,
      ),
    ).toEqual({
      ok: false,
      reason: "device_integrity_failed",
      detail: "MEETS_BASIC_INTEGRITY",
    });

    const emptyPayload = makePlayIntegrityFetch({ omitPayload: true });
    expect(
      await verifyPlayIntegrityToken(
        testServiceAccountJson,
        "tok",
        "expected-nonce-123456",
        emptyPayload.fetchMock,
      ),
    ).toEqual({ ok: false, reason: "missing_token_payload" });

    clearPlayIntegrityTokenCache();
    const oauthFail = makePlayIntegrityFetch({ oauthStatus: 400 });
    expect(
      await verifyPlayIntegrityToken(
        testServiceAccountJson,
        "tok",
        "expected-nonce-123456",
        oauthFail.fetchMock,
      ),
    ).toEqual({ ok: false, reason: "oauth_exchange_failed" });

    expect(
      await verifyPlayIntegrityToken(undefined, "tok", "nonce-123456789012"),
    ).toEqual({ ok: false, reason: "play_integrity_unconfigured" });
    expect(
      await verifyPlayIntegrityToken("{not-json", "tok", "nonce-123456789012"),
    ).toEqual({ ok: false, reason: "invalid_service_account" });
  });

  it("cancels unconsumed non-OK response bodies in Play Integrity OAuth and decode calls", async () => {
    const oauthCancel = vi.fn().mockResolvedValue(undefined);
    const oauthFailFetch = vi.fn(async () => ({
      ok: false,
      status: 500,
      body: { cancel: oauthCancel },
    }));
    const oauthRes = await verifyPlayIntegrityToken(
      testServiceAccountJson,
      "tok",
      "nonce_1234567890123456",
      oauthFailFetch as unknown as typeof fetch,
    );
    expect(oauthRes).toEqual({ ok: false, reason: "oauth_exchange_failed" });
    expect(oauthCancel).toHaveBeenCalledTimes(1);

    const decodeCancel = vi.fn().mockResolvedValue(undefined);
    const decodeFailFetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input) === GOOGLE_OAUTH_TOKEN_URL) {
        return new Response(
          JSON.stringify({ access_token: "ya29.test", expires_in: 3600 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return {
        ok: false,
        status: 503,
        body: { cancel: decodeCancel },
      } as unknown as Response;
    });
    const decodeRes = await verifyPlayIntegrityToken(
      testServiceAccountJson,
      "tok",
      "nonce_1234567890123456",
      decodeFailFetch as unknown as typeof fetch,
    );
    expect(decodeRes).toEqual({
      ok: false,
      reason: "play_integrity_http_503",
    });
    expect(decodeCancel).toHaveBeenCalledTimes(1);
  });

  it("handles JSON null/array responses cleanly, clamps excessive OAuth TTL, and uses native timingSafeEqual when available", async () => {
    expect(
      await verifyPlayIntegrityToken("null", "tok", "nonce-123456789012"),
    ).toEqual({ ok: false, reason: "invalid_service_account" });
    expect(
      await verifyPlayIntegrityToken("[]", "tok", "nonce-123456789012"),
    ).toEqual({ ok: false, reason: "invalid_service_account" });

    // OAuth JSON null -> clean oauth_exchange_failed (not TypeError)
    const oauthNullFetch = vi.fn(async () =>
      new Response("null", {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    expect(
      await verifyPlayIntegrityToken(
        testServiceAccountJson,
        "tok",
        "nonce-123456789012",
        oauthNullFetch as unknown as typeof fetch,
      ),
    ).toEqual({ ok: false, reason: "oauth_exchange_failed" });

    // Decode JSON null -> clean missing_token_payload (never uncaught TypeError 500)
    clearPlayIntegrityTokenCache();
    let oauthCalls = 0;
    const nullDecodeAndHugeTtlFetch = vi.fn(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        if (String(input) === GOOGLE_OAUTH_TOKEN_URL) {
          oauthCalls += 1;
          return new Response(
            JSON.stringify({
              access_token: "  ya29.trimmed-token  ",
              expires_in: 1e30,
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        expect(new Headers(init?.headers).get("Authorization")).toBe(
          "Bearer ya29.trimmed-token",
        );
        return new Response("null", {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      },
    );

    const t0 = 1_760_000_000_000;
    expect(
      await verifyPlayIntegrityToken(
        testServiceAccountJson,
        "tok",
        "nonce-123456789012",
        nullDecodeAndHugeTtlFetch as unknown as typeof fetch,
        t0,
      ),
    ).toEqual({ ok: false, reason: "missing_token_payload" });
    expect(oauthCalls).toBe(1);

    // Clamped TTL (<= 86_400s) forces refresh after 24h instead of caching forever as Infinity
    await verifyPlayIntegrityToken(
      testServiceAccountJson,
      "tok",
      "nonce-123456789012",
      nullDecodeAndHugeTtlFetch as unknown as typeof fetch,
      t0 + 86_401_000,
    );
    expect(oauthCalls).toBe(2);

    // Array tokenPayloadExternal -> clean missing_token_payload
    const arrayPayloadFetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input) === GOOGLE_OAUTH_TOKEN_URL) {
        return new Response(
          JSON.stringify({ access_token: "ya29.arr", expires_in: 3600 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ tokenPayloadExternal: [] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
    expect(
      await verifyPlayIntegrityToken(
        testServiceAccountJson,
        "tok",
        "nonce-123456789012",
        arrayPayloadFetch as unknown as typeof fetch,
        t0 + 180_000_000,
      ),
    ).toEqual({ ok: false, reason: "missing_token_payload" });

    // Delegates to Workers-native crypto.subtle.timingSafeEqual with 32-byte SHA-256 digests
    const subtleWithTse = crypto.subtle as SubtleCrypto & {
      timingSafeEqual?: (a: ArrayBuffer, b: ArrayBuffer) => boolean;
    };
    const origTse = subtleWithTse.timingSafeEqual;
    const tseSpy = vi.fn((a: ArrayBuffer, b: ArrayBuffer) => {
      expect(a.byteLength).toBe(32);
      expect(b.byteLength).toBe(32);
      return true;
    });
    subtleWithTse.timingSafeEqual = tseSpy;
    try {
      expect(await constantTimeEqual("a", "b")).toBe(true);
      expect(tseSpy).toHaveBeenCalledTimes(1);
    } finally {
      if (origTse === undefined) {
        delete subtleWithTse.timingSafeEqual;
      } else {
        subtleWithTse.timingSafeEqual = origTse;
      }
    }
  });
});
