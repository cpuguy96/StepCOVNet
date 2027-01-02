import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import worker from "../worker/index";
import { clearPlayIntegrityTokenCache } from "../worker/lib/playIntegrity";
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
import {
  createMemoryKv,
  createTestServiceAccount,
  fullMobileEnv,
  makeExecCtx,
  makePlayIntegrityFetch,
  makeWorkerEnv,
} from "./_mobileWorkerFixtures";

let testServiceAccountJson = "";

beforeAll(async () => {
  const sa = await createTestServiceAccount();
  testServiceAccountJson = sa.serviceAccountJson;
});

beforeEach(() => {
  clearPlayIntegrityTokenCache();
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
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
    const env = fullMobileEnv(testServiceAccountJson, { RATE_LIMIT_KV: kv });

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
    const rlEnv = fullMobileEnv(testServiceAccountJson, { RATE_LIMIT_KV: rlKv });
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
    const base = fullMobileEnv(testServiceAccountJson);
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
    const env = fullMobileEnv(testServiceAccountJson);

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
      fullMobileEnv(testServiceAccountJson, { MOBILE_DEV_SECRET: undefined }),
      fullMobileEnv(testServiceAccountJson, { MOBILE_DEV_SECRET: "   " }),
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
    const devEnv = fullMobileEnv(testServiceAccountJson, { MOBILE_DEV_SECRET: "dev-secret-abc" });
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
    const env = fullMobileEnv(testServiceAccountJson, { GOOGLE_PLAY_INTEGRITY_SA_JSON: undefined });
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
    const unsetEnv = fullMobileEnv(testServiceAccountJson, { MOBILE_DEV_SECRET: undefined });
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
    const env = fullMobileEnv(testServiceAccountJson, { RATE_LIMIT_KV: kv, MOBILE_DEV_SECRET: undefined });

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
    const env = fullMobileEnv(testServiceAccountJson, { RATE_LIMIT_KV: kv });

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
    const streamEnv = fullMobileEnv(testServiceAccountJson, { RATE_LIMIT_KV: streamKv });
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
    const env = fullMobileEnv(testServiceAccountJson);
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

  it("trims whitespace Modal secrets, rejects 0-byte buffered uploads before quota, and maps 3xx upstream redirects to 502", async () => {
    for (const badOverride of [
      { MODAL_INGRESS_URL: "  " },
      { MODAL_API_SECRET: "  " },
    ] satisfies Array<Partial<MobileJobsEnv>>) {
      const wsEnv = fullMobileEnv(testServiceAccountJson, badOverride);
      expect(
        (
          await handleMobileJobCreate(
            new Request("https://stepcov.net/api/mobile/jobs", {
              method: "POST",
              body: new Uint8Array([1, 2, 3]),
            }),
            wsEnv,
          )
        ).status,
      ).toBe(503);
      expect(
        (
          await handleMobileJobPoll(
            new Request("https://stepcov.net/api/mobile/jobs/mob_ws_1"),
            wsEnv,
            "mob_ws_1",
          )
        ).status,
      ).toBe(503);
    }

    const { kv: rateKv, store: rateStore } = createMemoryKv();
    const { kv: cacheKv } = createMemoryKv();
    const env = fullMobileEnv(testServiceAccountJson, {
      RATE_LIMIT_KV: rateKv,
      CHART_CACHE_KV: cacheKv,
      MODAL_INGRESS_URL: "  https://modal.example/  ",
      MODAL_API_SECRET: "  modal-secret-xyz  ",
    });
    const redirCreateCancel = vi.fn().mockResolvedValue(undefined);
    const redirPollCancel = vi.fn().mockResolvedValue(undefined);
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      expect(new Headers(init?.headers).get("Authorization")).toBe(
        "Bearer modal-secret-xyz",
      );
      if (String(input) === "https://modal.example/jobs") {
        return {
          ok: false,
          status: 302,
          headers: new Headers({ "Content-Type": "application/json" }),
          body: { cancel: redirCreateCancel },
        } as unknown as Response;
      }
      return {
        ok: false,
        status: 301,
        headers: new Headers({ "Content-Type": "APPLICATION/JSON" }),
        body: { cancel: redirPollCancel },
      } as unknown as Response;
    });

    const emptyStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.close();
      },
    });
    const emptyRes = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: {
          "X-Mobile-Dev-Secret": "dev-secret-abc",
          "CF-Connecting-IP": "198.51.100.89",
        },
        body: emptyStream,
        // @ts-expect-error Node Fetch requires duplex for ReadableStream bodies
        duplex: "half",
      }),
      env,
      fetchMock as unknown as typeof fetch,
    );
    expect(emptyRes.status).toBe(400);
    expect(rateStore.size).toBe(0);
    expect(fetchMock).not.toHaveBeenCalled();

    const redirCreate = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: {
          "X-Mobile-Dev-Secret": "dev-secret-abc",
          "CF-Connecting-IP": "198.51.100.89",
        },
        body: new Uint8Array([1, 2, 3]),
      }),
      env,
      fetchMock as unknown as typeof fetch,
    );
    expect(redirCreate.status).toBe(502);
    expect(redirCreateCancel).toHaveBeenCalledTimes(1);

    const redirPoll = await handleMobileJobPoll(
      new Request("https://stepcov.net/api/mobile/jobs/mob_redir_1", {
        headers: { "CF-Connecting-IP": "198.51.100.89" },
      }),
      env,
      "mob_redir_1",
      fetchMock as unknown as typeof fetch,
    );
    expect(redirPoll.status).toBe(502);
    expect(redirPollCancel).toHaveBeenCalledTimes(1);
  });
});
