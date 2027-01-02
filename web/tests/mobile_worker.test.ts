import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import worker, { type WorkerEnv } from "../worker/index";
import {
  clearPlayIntegrityTokenCache,
  constantTimeEqual,
  generateMobileNonce,
  GOOGLE_OAUTH_TOKEN_URL,
  normalizeBase64UrlNonce,
  PLAY_INTEGRITY_DECODE_URL,
  PLAY_INTEGRITY_PACKAGE_NAME,
  PLAY_INTEGRITY_SCOPE,
  verifyPlayIntegrityToken,
} from "../worker/lib/playIntegrity";
import {
  checkAndIncrementIpQuota,
  GLOBAL_DAILY_LIMIT,
  MAX_AUDIO_BYTES,
  POLL_MINUTE_LIMIT,
} from "../worker/lib/rateLimit";
import {
  ALLOWED_MOBILE_DEV_ORIGINS,
  ALLOWED_MOBILE_ORIGINS,
  handleMobileChallenge,
  handleMobileJobCreate,
  handleMobileJobPoll,
  MOBILE_NONCE_TTL_SEC,
  type MobileJobsEnv,
} from "../worker/routes/mobileJobs";

interface MemoryKvRecord {
  value: string;
  expirationTtl?: number;
}

function createMemoryKv(): {
  kv: KVNamespace;
  store: Map<string, MemoryKvRecord>;
} {
  const store = new Map<string, MemoryKvRecord>();
  const kv = {
    async get(key: string) {
      return store.get(key)?.value ?? null;
    },
    async put(
      key: string,
      value: string,
      options?: { expirationTtl?: number },
    ) {
      store.set(key, { value, expirationTtl: options?.expirationTtl });
    },
    async delete(key: string) {
      store.delete(key);
    },
  } as unknown as KVNamespace;
  return { kv, store };
}

function arrayBufferToPem(buffer: ArrayBuffer, label: string): string {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  const b64 = btoa(binary);
  const lines = b64.match(/.{1,64}/g) ?? [];
  return `-----BEGIN ${label}-----\n${lines.join("\n")}\n-----END ${label}-----`;
}

function base64UrlDecodeToBytes(input: string): Uint8Array<ArrayBuffer> {
  const padded = input
    .replace(/-/g, "+")
    .replace(/_/g, "/")
    .padEnd(Math.ceil(input.length / 4) * 4, "=");
  const binary = atob(padded);
  const buf = new ArrayBuffer(binary.length);
  const view = new Uint8Array(buf);
  for (let i = 0; i < binary.length; i++) {
    view[i] = binary.charCodeAt(i);
  }
  return view;
}

function base64UrlDecodeJson(input: string): Record<string, unknown> {
  const text = new TextDecoder().decode(base64UrlDecodeToBytes(input));
  return JSON.parse(text) as Record<string, unknown>;
}

let testServiceAccountJson = "";
let testPublicKey: CryptoKey;

beforeAll(async () => {
  const pair = await crypto.subtle.generateKey(
    {
      name: "RSASSA-PKCS1-v1_5",
      modulusLength: 2048,
      publicExponent: new Uint8Array([1, 0, 1]),
      hash: "SHA-256",
    },
    true,
    ["sign", "verify"],
  );
  testPublicKey = pair.publicKey;
  const pkcs8 = await crypto.subtle.exportKey("pkcs8", pair.privateKey);
  testServiceAccountJson = JSON.stringify({
    client_email: "play-integrity-test@stepcov.iam.gserviceaccount.com",
    private_key: arrayBufferToPem(pkcs8, "PRIVATE KEY"),
  });
});

beforeEach(() => {
  clearPlayIntegrityTokenCache();
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

function makeExecCtx(): ExecutionContext {
  return {
    waitUntil: vi.fn(),
    passThroughOnException: vi.fn(),
    props: {},
  } as unknown as ExecutionContext;
}

function makeWorkerEnv(overrides: Partial<WorkerEnv> = {}): WorkerEnv {
  return {
    ASSETS: {
      fetch: vi.fn(async () => new Response("asset", { status: 200 })),
    } as unknown as Fetcher,
    ...overrides,
  };
}

function fullMobileEnv(overrides: Partial<MobileJobsEnv> = {}): MobileJobsEnv {
  const { kv } = createMemoryKv();
  return {
    UPLOAD_ENABLED: "true",
    RATE_LIMIT_KV: kv,
    MODAL_INGRESS_URL: "https://modal.example",
    MODAL_API_SECRET: "modal-secret-xyz",
    GOOGLE_PLAY_INTEGRITY_SA_JSON: testServiceAccountJson,
    MOBILE_DEV_SECRET: "dev-secret-abc",
    ...overrides,
  };
}

function makePlayIntegrityFetch(
  overrides: {
    packageName?: string;
    nonce?: string;
    appVerdict?: string;
    deviceVerdicts?: string[];
    oauthStatus?: number;
    expiresIn?: number;
    decodeStatus?: number;
    omitPayload?: boolean;
  } = {},
) {
  let oauthCalls = 0;
  let decodeCalls = 0;
  let lastAssertion = "";
  let lastAccessToken = "";

  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input.toString();
    if (url === GOOGLE_OAUTH_TOKEN_URL) {
      oauthCalls += 1;
      const bodyText = String(init?.body ?? "");
      const params = new URLSearchParams(bodyText);
      lastAssertion = params.get("assertion") ?? "";
      if ((overrides.oauthStatus ?? 200) !== 200) {
        return new Response(JSON.stringify({ error: "invalid_grant" }), {
          status: overrides.oauthStatus,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          access_token: `ya29.token-${oauthCalls}`,
          expires_in: overrides.expiresIn ?? 3600,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (url === PLAY_INTEGRITY_DECODE_URL) {
      decodeCalls += 1;
      const headers = new Headers(init?.headers);
      lastAccessToken = headers.get("Authorization") ?? "";
      if ((overrides.decodeStatus ?? 200) !== 200) {
        return new Response(JSON.stringify({ error: { message: "denied" } }), {
          status: overrides.decodeStatus,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (overrides.omitPayload) {
        return new Response(JSON.stringify({}), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          tokenPayloadExternal: {
            requestDetails: {
              requestPackageName:
                overrides.packageName ?? PLAY_INTEGRITY_PACKAGE_NAME,
              nonce: overrides.nonce ?? "expected-nonce-123456",
            },
            appIntegrity: {
              appRecognitionVerdict: overrides.appVerdict ?? "PLAY_RECOGNIZED",
            },
            deviceIntegrity: {
              deviceRecognitionVerdict: overrides.deviceVerdicts ?? [
                "MEETS_DEVICE_INTEGRITY",
              ],
            },
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    throw new Error(`Unexpected fetch URL: ${url}`);
  });

  return {
    fetchMock: fetchMock as unknown as typeof fetch,
    getStats: () => ({ oauthCalls, decodeCalls, lastAssertion, lastAccessToken }),
  };
}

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
});

describe("Mobile Worker API routes (worker/routes/mobileJobs.ts)", () => {
  it("fails closed on GET /api/mobile/challenge when disabled or missing KV", async () => {
    const resDisabled = await handleMobileChallenge(
      new Request("https://stepcov.net/api/mobile/challenge"),
      { UPLOAD_ENABLED: "false", RATE_LIMIT_KV: createMemoryKv().kv },
    );
    expect(resDisabled.status).toBe(503);

    const resNoKv = await handleMobileChallenge(
      new Request("https://stepcov.net/api/mobile/challenge"),
      { UPLOAD_ENABLED: "true" },
    );
    expect(resNoKv.status).toBe(503);
  });

  it("issues 32-byte base64url nonces stored in KV for 300s and enforces rate limits + CORS", async () => {
    const { kv, store } = createMemoryKv();
    const env = fullMobileEnv({ RATE_LIMIT_KV: kv });

    for (const origin of [
      ...ALLOWED_MOBILE_ORIGINS,
      ...ALLOWED_MOBILE_DEV_ORIGINS,
    ]) {
      const preflight = await handleMobileChallenge(
        new Request("https://stepcov.net/api/mobile/challenge", {
          method: "OPTIONS",
          headers: { Origin: origin },
        }),
        env,
      );
      expect(preflight.status).toBe(204);
      expect(preflight.headers.get("Access-Control-Allow-Origin")).toBe(origin);
      expect(preflight.headers.get("Vary")).toBe("Origin");
      expect(preflight.headers.get("Access-Control-Allow-Methods")).toBe(
        "GET, OPTIONS",
      );
    }

    const evilRes = await handleMobileChallenge(
      new Request("https://stepcov.net/api/mobile/challenge", {
        headers: { Origin: "https://evil.example" },
      }),
      env,
    );
    expect(evilRes.status).toBe(403);
    expect(evilRes.headers.get("Access-Control-Allow-Origin")).toBeNull();

    const okRes = await handleMobileChallenge(
      new Request("https://stepcov.net/api/mobile/challenge", {
        headers: {
          Origin: "capacitor://localhost",
          "CF-Connecting-IP": "198.51.100.20",
        },
      }),
      env,
    );
    expect(okRes.status).toBe(200);
    expect(okRes.headers.get("Access-Control-Allow-Origin")).toBe(
      "capacitor://localhost",
    );
    const body = (await okRes.json()) as {
      nonce: string;
      expires_in_sec: number;
    };
    expect(body.nonce).toMatch(/^[\w-]{43}$/);
    expect(body.expires_in_sec).toBe(MOBILE_NONCE_TTL_SEC);
    expect(store.get(`mob:nonce:${body.nonce}`)).toEqual({
      value: "1",
      expirationTtl: 300,
    });

    const badMethod = await handleMobileChallenge(
      new Request("https://stepcov.net/api/mobile/challenge", {
        method: "POST",
      }),
      env,
    );
    expect(badMethod.status).toBe(405);
    expect(badMethod.headers.get("Allow")).toBe("GET, OPTIONS");

    // Exceed minute rate limit
    const { kv: rlKv } = createMemoryKv();
    const rlEnv = fullMobileEnv({ RATE_LIMIT_KV: rlKv });
    for (let i = 0; i < POLL_MINUTE_LIMIT; i++) {
      const r = await handleMobileChallenge(
        new Request("https://stepcov.net/api/mobile/challenge", {
          headers: { "CF-Connecting-IP": "198.51.100.21" },
        }),
        rlEnv,
      );
      expect(r.status).toBe(200);
    }
    const throttled = await handleMobileChallenge(
      new Request("https://stepcov.net/api/mobile/challenge", {
        headers: { "CF-Connecting-IP": "198.51.100.21" },
      }),
      rlEnv,
    );
    expect(throttled.status).toBe(429);
    expect(throttled.headers.get("Retry-After")).toBeTruthy();
  });

  it("fails closed on POST /api/mobile/jobs unless all required config and at least one auth secret are set", async () => {
    const base = fullMobileEnv();
    for (const partial of [
      { UPLOAD_ENABLED: "false" },
      { MODAL_INGRESS_URL: undefined },
      { MODAL_API_SECRET: undefined },
      { RATE_LIMIT_KV: undefined },
      { GOOGLE_PLAY_INTEGRITY_SA_JSON: undefined, MOBILE_DEV_SECRET: undefined },
    ] satisfies Array<Partial<MobileJobsEnv>>) {
      const res = await handleMobileJobCreate(
        new Request("https://stepcov.net/api/mobile/jobs", {
          method: "POST",
          body: new Uint8Array([1, 2, 3]),
        }),
        { ...base, ...partial },
      );
      expect(res.status).toBe(503);
    }
  });

  it("enforces strict CORS preflight and origin allowlist on POST /api/mobile/jobs", async () => {
    const env = fullMobileEnv();

    const preflight = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "OPTIONS",
        headers: { Origin: "http://localhost:5175" },
      }),
      env,
    );
    expect(preflight.status).toBe(204);
    expect(preflight.headers.get("Access-Control-Allow-Origin")).toBe(
      "http://localhost:5175",
    );
    const allowHeaders = preflight.headers.get("Access-Control-Allow-Headers") ?? "";
    for (const h of [
      "Content-Type",
      "X-Audio-Filename",
      "X-Song-Title",
      "X-Client-Platform",
      "X-Mobile-Nonce",
      "X-Play-Integrity-Token",
      "X-Mobile-Dev-Secret",
    ]) {
      expect(allowHeaders).toContain(h);
    }

    const rejected = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: {
          Origin: "https://stepcov.net.evil.com",
          "X-Mobile-Dev-Secret": "dev-secret-abc",
        },
        body: new Uint8Array([1, 2, 3]),
      }),
      env,
    );
    expect(rejected.status).toBe(403);
    expect(rejected.headers.get("Access-Control-Allow-Origin")).toBeNull();
  });

  it("restricts dev browser origins to MOBILE_DEV_SECRET-configured envs while always allowing production origins", async () => {
    expect([...ALLOWED_MOBILE_ORIGINS].sort()).toEqual([
      "capacitor://localhost",
      "https://localhost",
    ]);
    expect([...ALLOWED_MOBILE_DEV_ORIGINS].sort()).toEqual([
      "http://127.0.0.1:5175",
      "http://localhost",
      "http://localhost:5175",
    ]);

    const prodEnvs = [
      fullMobileEnv({ MOBILE_DEV_SECRET: undefined }),
      fullMobileEnv({ MOBILE_DEV_SECRET: "   " }),
    ];
    for (const prodEnv of prodEnvs) {
      // Production origins and missing Origin remain allowed on all routes
      for (const origin of ALLOWED_MOBILE_ORIGINS) {
        const ch = await handleMobileChallenge(
          new Request("https://stepcov.net/api/mobile/challenge", {
            method: "OPTIONS",
            headers: { Origin: origin },
          }),
          prodEnv,
        );
        expect(ch.status).toBe(204);
        expect(ch.headers.get("Access-Control-Allow-Origin")).toBe(origin);

        const cr = await handleMobileJobCreate(
          new Request("https://stepcov.net/api/mobile/jobs", {
            method: "OPTIONS",
            headers: { Origin: origin },
          }),
          prodEnv,
        );
        expect(cr.status).toBe(204);
        expect(cr.headers.get("Access-Control-Allow-Origin")).toBe(origin);

        const pl = await handleMobileJobPoll(
          new Request("https://stepcov.net/api/mobile/jobs/mob_1234", {
            method: "OPTIONS",
            headers: { Origin: origin },
          }),
          prodEnv,
          "mob_1234",
        );
        expect(pl.status).toBe(204);
        expect(pl.headers.get("Access-Control-Allow-Origin")).toBe(origin);
      }

      // No Origin header remains allowed in production
      const noOriginCh = await handleMobileChallenge(
        new Request("https://stepcov.net/api/mobile/challenge", {
          headers: { "CF-Connecting-IP": "198.51.100.77" },
        }),
        prodEnv,
      );
      expect(noOriginCh.status).toBe(200);
      expect(noOriginCh.headers.get("Access-Control-Allow-Origin")).toBeNull();

      // Local dev browser origins must be rejected with 403 in pure production
      for (const devOrigin of ALLOWED_MOBILE_DEV_ORIGINS) {
        const ch = await handleMobileChallenge(
          new Request("https://stepcov.net/api/mobile/challenge", {
            headers: { Origin: devOrigin },
          }),
          prodEnv,
        );
        expect(ch.status).toBe(403);
        expect(ch.headers.get("Access-Control-Allow-Origin")).toBeNull();

        const cr = await handleMobileJobCreate(
          new Request("https://stepcov.net/api/mobile/jobs", {
            method: "OPTIONS",
            headers: { Origin: devOrigin },
          }),
          prodEnv,
        );
        expect(cr.status).toBe(403);
        expect(cr.headers.get("Access-Control-Allow-Origin")).toBeNull();

        const pl = await handleMobileJobPoll(
          new Request("https://stepcov.net/api/mobile/jobs/mob_1234", {
            headers: { Origin: devOrigin },
          }),
          prodEnv,
          "mob_1234",
        );
        expect(pl.status).toBe(403);
        expect(pl.headers.get("Access-Control-Allow-Origin")).toBeNull();
      }
    }

    // With MOBILE_DEV_SECRET configured, http://127.0.0.1:5175 is allowed
    const devEnv = fullMobileEnv({ MOBILE_DEV_SECRET: "dev-secret-abc" });
    const devCh = await handleMobileChallenge(
      new Request("https://stepcov.net/api/mobile/challenge", {
        headers: {
          Origin: "http://127.0.0.1:5175",
          "CF-Connecting-IP": "198.51.100.78",
        },
      }),
      devEnv,
    );
    expect(devCh.status).toBe(200);
    expect(devCh.headers.get("Access-Control-Allow-Origin")).toBe(
      "http://127.0.0.1:5175",
    );

    const devCreatePreflight = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "OPTIONS",
        headers: { Origin: "http://127.0.0.1:5175" },
      }),
      devEnv,
    );
    expect(devCreatePreflight.status).toBe(204);
    expect(devCreatePreflight.headers.get("Access-Control-Allow-Origin")).toBe(
      "http://127.0.0.1:5175",
    );
  });

  it("authenticates POST /api/mobile/jobs with MOBILE_DEV_SECRET and rejects unset/wrong/empty secrets", async () => {
    const env = fullMobileEnv({ GOOGLE_PLAY_INTEGRITY_SA_JSON: undefined });
    const upstreamFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      expect(String(input)).toBe("https://modal.example/jobs");
      const h = new Headers(init?.headers);
      expect(h.get("Authorization")).toBe("Bearer modal-secret-xyz");
      expect(h.get("X-Audio-Filename")).toBe("song.mp3");
      expect(h.get("X-Song-Title")).toBe("My Song");
      expect(h.get("Content-Type")).toBe("audio/mpeg");
      return new Response(JSON.stringify({ job_id: "mob_job_1", status: "queued" }), {
        status: 202,
        headers: { "Content-Type": "application/json" },
      });
    });

    const ok = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: {
          Origin: "https://localhost",
          "Content-Type": "audio/mpeg",
          "X-Audio-Filename": "song.mp3",
          "X-Song-Title": "My Song",
          "X-Mobile-Dev-Secret": "dev-secret-abc",
          "CF-Connecting-IP": "198.51.100.30",
        },
        body: new Uint8Array([0xff, 0xfb, 0x90, 0x00]),
      }),
      env,
      upstreamFetch as unknown as typeof fetch,
    );
    expect(ok.status).toBe(202);
    expect(ok.headers.get("Access-Control-Allow-Origin")).toBe("https://localhost");
    expect(await ok.json()).toEqual({ job_id: "mob_job_1", status: "queued" });

    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    for (const secret of ["wrong-secret", ""]) {
      const bad = await handleMobileJobCreate(
        new Request("https://stepcov.net/api/mobile/jobs", {
          method: "POST",
          headers: { "X-Mobile-Dev-Secret": secret },
          body: new Uint8Array([1, 2, 3]),
        }),
        env,
        upstreamFetch as unknown as typeof fetch,
      );
      expect(bad.status).toBe(403);
    }
    // Never accept dev secret header when MOBILE_DEV_SECRET is unset
    const unsetEnv = fullMobileEnv({ MOBILE_DEV_SECRET: undefined });
    const badUnset = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: { "X-Mobile-Dev-Secret": "dev-secret-abc" },
        body: new Uint8Array([1, 2, 3]),
      }),
      unsetEnv,
      upstreamFetch as unknown as typeof fetch,
    );
    expect(badUnset.status).toBe(403);
    for (const call of warnSpy.mock.calls) {
      expect(String(call[0])).not.toContain("dev-secret-abc");
      expect(String(call[0])).not.toContain("wrong-secret");
    }
  });

  it("verifies Android Play Integrity, consumes single-use nonce, rejects replays/iOS/unknown platforms, and avoids secret leakage in logs", async () => {
    const { kv, store } = createMemoryKv();
    const env = fullMobileEnv({ RATE_LIMIT_KV: kv, MOBILE_DEV_SECRET: undefined });

    const challengeRes = await handleMobileChallenge(
      new Request("https://stepcov.net/api/mobile/challenge", {
        headers: { "CF-Connecting-IP": "198.51.100.40" },
      }),
      env,
    );
    const { nonce } = (await challengeRes.json()) as { nonce: string };
    expect(store.has(`mob:nonce:${nonce}`)).toBe(true);

    // Google Play Integrity decodeIntegrityToken pads 32-byte base64url nonces with "=".
    const piMock = makePlayIntegrityFetch({ nonce: `${nonce}=` });
    const combinedFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "https://modal.example/jobs") {
        return new Response(JSON.stringify({ job_id: "android_job_1" }), {
          status: 202,
          headers: { "Content-Type": "application/json" },
        });
      }
      return piMock.fetchMock(input, init);
    });

    const ok = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: {
          "Content-Type": "audio/mpeg",
          "X-Client-Platform": "android",
          "X-Mobile-Nonce": nonce,
          "X-Play-Integrity-Token": "super-secret-integrity-token",
          "CF-Connecting-IP": "198.51.100.40",
        },
        body: new Uint8Array([1, 2, 3, 4]),
      }),
      env,
      combinedFetch as unknown as typeof fetch,
    );
    expect(ok.status).toBe(202);
    expect(await ok.json()).toEqual({ job_id: "android_job_1" });
    // Nonce consumed from KV
    expect(store.has(`mob:nonce:${nonce}`)).toBe(false);

    // Replay must fail closed without calling Google Play Integrity again
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    const replay = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: {
          "X-Client-Platform": "android",
          "X-Mobile-Nonce": nonce,
          "X-Play-Integrity-Token": "super-secret-integrity-token",
          "CF-Connecting-IP": "198.51.100.40",
        },
        body: new Uint8Array([1, 2, 3, 4]),
      }),
      env,
      combinedFetch as unknown as typeof fetch,
    );
    expect(replay.status).toBe(403);
    expect(piMock.getStats().decodeCalls).toBe(1);

    // iOS returns 501 placeholder for v1.1 App Attest
    const iosRes = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: { "X-Client-Platform": "ios" },
        body: new Uint8Array([1, 2, 3]),
      }),
      env,
      combinedFetch as unknown as typeof fetch,
    );
    expect(iosRes.status).toBe(501);

    // Unknown/missing platform returns 403
    const otherRes = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: { "X-Client-Platform": "web" },
        body: new Uint8Array([1, 2, 3]),
      }),
      env,
      combinedFetch as unknown as typeof fetch,
    );
    expect(otherRes.status).toBe(403);

    for (const call of warnSpy.mock.calls) {
      const logLine = String(call[0]);
      expect(() => JSON.parse(logLine)).not.toThrow();
      expect(logLine).not.toContain("super-secret-integrity-token");
      expect(logLine).not.toContain(nonce);
    }
  });

  it("shares the global 100/day Modal quota with web uploads and caps audio at 25 MB", async () => {
    const { kv } = createMemoryKv();
    const env = fullMobileEnv({ RATE_LIMIT_KV: kv });

    // Oversized Content-Length -> 413, invalid Content-Length -> 400, missing body -> 400
    const badLen = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: { "Content-Length": "abc" },
        body: new Uint8Array([1]),
      }),
      env,
    );
    expect(badLen.status).toBe(400);

    const tooBigLen = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: { "Content-Length": String(MAX_AUDIO_BYTES + 1) },
        body: new Uint8Array([1]),
      }),
      env,
    );
    expect(tooBigLen.status).toBe(413);

    const noBody = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: { "X-Mobile-Dev-Secret": "dev-secret-abc" },
      }),
      env,
    );
    expect(noBody.status).toBe(400);

    // Exhaust shared global daily quota via web helper
    const nowMs = Date.now();
    for (let i = 0; i < GLOBAL_DAILY_LIMIT; i++) {
      await checkAndIncrementIpQuota(kv, `203.0.113.${i}`, nowMs);
    }
    const capped = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: {
          "X-Mobile-Dev-Secret": "dev-secret-abc",
          "CF-Connecting-IP": "198.51.100.250",
        },
        body: new Uint8Array([1, 2, 3]),
      }),
      env,
      vi.fn() as unknown as typeof fetch,
    );
    expect(capped.status).toBe(429);
    expect(capped.headers.get("Retry-After")).toBeTruthy();

    // Streaming body over 25 MB without Content-Length returns 413
    const { kv: streamKv } = createMemoryKv();
    const streamEnv = fullMobileEnv({ RATE_LIMIT_KV: streamKv });
    const bigStream = new ReadableStream<Uint8Array>({
      start(controller) {
        const chunk = new Uint8Array(5 * 1024 * 1024);
        for (let i = 0; i < 6; i++) controller.enqueue(chunk);
        controller.close();
      },
    });
    const consumingFetch = vi.fn(async (_url: RequestInfo | URL, init?: RequestInit) => {
      const reader = (init?.body as ReadableStream<Uint8Array>).getReader();
      while (!(await reader.read()).done) {
        // drain
      }
      return new Response("{}", { status: 200 });
    });
    const streamRes = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: {
          "X-Mobile-Dev-Secret": "dev-secret-abc",
          "CF-Connecting-IP": "198.51.100.251",
        },
        body: bigStream,
        // @ts-expect-error Node Fetch requires duplex for ReadableStream bodies
        duplex: "half",
      }),
      streamEnv,
      consumingFetch as unknown as typeof fetch,
    );
    expect(streamRes.status).toBe(413);
  });

  it("proxies GET /api/mobile/jobs/:id with CORS, job ID validation, and rate limits", async () => {
    const env = fullMobileEnv();
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      expect(String(input)).toBe("https://modal.example/jobs/mob_1234");
      expect(new Headers(init?.headers).get("Authorization")).toBe(
        "Bearer modal-secret-xyz",
      );
      return new Response(JSON.stringify({ status: "done", sm: "#TITLE:Test;" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const ok = await handleMobileJobPoll(
      new Request("https://stepcov.net/api/mobile/jobs/mob_1234", {
        headers: {
          Origin: "http://localhost",
          "CF-Connecting-IP": "198.51.100.50",
        },
      }),
      env,
      "mob_1234",
      fetchMock as unknown as typeof fetch,
    );
    expect(ok.status).toBe(200);
    expect(ok.headers.get("Access-Control-Allow-Origin")).toBe("http://localhost");
    expect(await ok.json()).toEqual({ status: "done", sm: "#TITLE:Test;" });

    const badId = await handleMobileJobPoll(
      new Request("https://stepcov.net/api/mobile/jobs/x"),
      env,
      "x",
      fetchMock as unknown as typeof fetch,
    );
    expect(badId.status).toBe(400);

    const evilOrigin = await handleMobileJobPoll(
      new Request("https://stepcov.net/api/mobile/jobs/mob_1234", {
        headers: { Origin: "https://attacker.example" },
      }),
      env,
      "mob_1234",
      fetchMock as unknown as typeof fetch,
    );
    expect(evilOrigin.status).toBe(403);

    const badMethod = await handleMobileJobPoll(
      new Request("https://stepcov.net/api/mobile/jobs/mob_1234", {
        method: "POST",
      }),
      env,
      "mob_1234",
      fetchMock as unknown as typeof fetch,
    );
    expect(badMethod.status).toBe(405);
    expect(badMethod.headers.get("Allow")).toBe("GET, OPTIONS");

    const disabled = await handleMobileJobPoll(
      new Request("https://stepcov.net/api/mobile/jobs/mob_1234"),
      { ...env, UPLOAD_ENABLED: "false" },
      "mob_1234",
      fetchMock as unknown as typeof fetch,
    );
    expect(disabled.status).toBe(503);

    const errSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    const failingFetch = vi.fn(async () => {
      throw new Error("network down");
    });
    const upstreamErr = await handleMobileJobPoll(
      new Request("https://stepcov.net/api/mobile/jobs/mob_1234", {
        headers: { "CF-Connecting-IP": "198.51.100.51" },
      }),
      env,
      "mob_1234",
      failingFetch as unknown as typeof fetch,
    );
    expect(upstreamErr.status).toBe(502);
    expect(errSpy).toHaveBeenCalledTimes(1);

    const preflight = await handleMobileJobPoll(
      new Request("https://stepcov.net/api/mobile/jobs/mob_1234", {
        method: "OPTIONS",
        headers: { Origin: "http://127.0.0.1:5175" },
      }),
      env,
      "mob_1234",
      fetchMock as unknown as typeof fetch,
    );
    expect(preflight.status).toBe(204);
    expect(preflight.headers.get("Access-Control-Allow-Origin")).toBe(
      "http://127.0.0.1:5175",
    );
  });

  it("routes /api/mobile/* through worker/index.ts with security headers", async () => {
    const { kv } = createMemoryKv();
    const env = makeWorkerEnv({
      UPLOAD_ENABLED: "true",
      RATE_LIMIT_KV: kv,
      MODAL_INGRESS_URL: "https://modal.example",
      MODAL_API_SECRET: "modal-secret-xyz",
      MOBILE_DEV_SECRET: "dev-secret-abc",
    });
    const ctx = makeExecCtx();

    const ch = await worker.fetch(
      new Request("https://stepcov.net/api/mobile/challenge/", {
        headers: { Origin: "capacitor://localhost" },
      }),
      env,
      ctx,
    );
    expect(ch.status).toBe(200);
    expect(ch.headers.get("X-Content-Type-Options")).toBe("nosniff");
    expect(ch.headers.get("Access-Control-Allow-Origin")).toBe(
      "capacitor://localhost",
    );

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "https://modal.example/jobs") {
          return new Response(JSON.stringify({ job_id: "job_abc1" }), {
            status: 202,
            headers: { "Content-Type": "application/json" },
          });
        }
        return new Response(JSON.stringify({ status: "queued" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }),
    );

    const create = await worker.fetch(
      new Request("https://stepcov.net/api/mobile/jobs/", {
        method: "POST",
        headers: {
          "X-Mobile-Dev-Secret": "dev-secret-abc",
          "CF-Connecting-IP": "198.51.100.60",
        },
        body: new Uint8Array([1, 2, 3]),
      }),
      env,
      ctx,
    );
    expect(create.status).toBe(202);
    expect(create.headers.get("X-Frame-Options")).toBe("DENY");

    const poll = await worker.fetch(
      new Request("https://stepcov.net/api/mobile/jobs/job_abc1/", {
        headers: { "CF-Connecting-IP": "198.51.100.60" },
      }),
      env,
      ctx,
    );
    expect(poll.status).toBe(200);
    expect(await poll.json()).toEqual({ status: "queued" });

    const badEnc = await worker.fetch(
      new Request("https://stepcov.net/api/mobile/jobs/%ZZ"),
      env,
      ctx,
    );
    expect(badEnc.status).toBe(400);
  });

  it("cancels unconsumed non-JSON upstream bodies on mobile create and poll", async () => {
    const { kv } = createMemoryKv();
    const env: MobileJobsEnv = {
      UPLOAD_ENABLED: "true",
      RATE_LIMIT_KV: kv,
      MODAL_INGRESS_URL: "https://modal.example",
      MODAL_API_SECRET: "modal-secret-xyz",
      MOBILE_DEV_SECRET: "dev-secret-abc",
    };
    const createCancel = vi.fn().mockResolvedValue(undefined);
    const pollCancel = vi.fn().mockResolvedValue(undefined);
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "https://modal.example/jobs") {
        return {
          ok: false,
          status: 503,
          headers: new Headers({ "Content-Type": "text/html" }),
          body: { cancel: createCancel },
        } as unknown as Response;
      }
      return {
        ok: false,
        status: 502,
        headers: new Headers({ "Content-Type": "text/plain" }),
        body: { cancel: pollCancel },
      } as unknown as Response;
    });

    const createRes = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: {
          "X-Mobile-Dev-Secret": "dev-secret-abc",
          "CF-Connecting-IP": "198.51.100.77",
        },
        body: new Uint8Array([1, 2, 3]),
      }),
      env,
      fetchMock as unknown as typeof fetch,
    );
    expect(createRes.status).toBe(503);
    expect(createCancel).toHaveBeenCalledTimes(1);

    const pollRes = await handleMobileJobPoll(
      new Request("https://stepcov.net/api/mobile/jobs/mob_job_999", {
        headers: { "CF-Connecting-IP": "198.51.100.77" },
      }),
      env,
      "mob_job_999",
      fetchMock as unknown as typeof fetch,
    );
    expect(pollRes.status).toBe(502);
    expect(pollCancel).toHaveBeenCalledTimes(1);
    expect(warnSpy).toHaveBeenCalledTimes(2);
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
});
