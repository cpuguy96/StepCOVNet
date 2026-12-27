import { afterEach, describe, expect, it, vi } from "vitest";
import {
  checkAndIncrementIpQuota,
  checkPollIpRate,
  DAILY_LIMIT,
  GLOBAL_DAILY_LIMIT,
  HOURLY_LIMIT,
  MAX_AUDIO_BYTES,
  POLL_MINUTE_LIMIT,
  verifyTurnstileToken,
  type MinimalKV,
} from "../worker/lib/rateLimit";
import {
  handleJobCreate,
  handleJobPoll,
  type JobPollEnv,
  type JobsEnv,
} from "../worker/routes/jobs";

function createMemoryKv(): MinimalKV {
  const store = new Map<string, string>();
  return {
    async get(key: string) {
      return store.get(key) ?? null;
    },
    async put(key: string, value: string) {
      store.set(key, value);
    },
  };
}

function fullJobsEnv(overrides: Partial<JobsEnv> = {}): JobsEnv {
  return {
    UPLOAD_ENABLED: "true",
    RATE_LIMIT_KV: createMemoryKv() as unknown as KVNamespace,
    TURNSTILE_SECRET_KEY: "ts-secret",
    TURNSTILE_HOSTNAMES: "stepcov.net,www.stepcov.net",
    MODAL_INGRESS_URL: "https://modal.example",
    MODAL_API_SECRET: "secret-abc",
    ...overrides,
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Cloudflare API rate limiting & Turnstile helpers", () => {
  it("enforces the hourly per-IP quota and resets on the next hour bucket", async () => {
    const kv = createMemoryKv();
    const baseMs = 1_760_000_000_000;

    for (let i = 1; i <= HOURLY_LIMIT; i++) {
      const res = await checkAndIncrementIpQuota(kv, "203.0.113.10", baseMs);
      expect(res.allowed).toBe(true);
      expect(res.hourlyCount).toBe(i);
    }

    const blocked = await checkAndIncrementIpQuota(kv, "203.0.113.10", baseMs);
    expect(blocked.allowed).toBe(false);
    expect(blocked.retryAfterSec).toBeGreaterThan(0);

    const nextHour = await checkAndIncrementIpQuota(
      kv,
      "203.0.113.10",
      baseMs + 3_600_000,
    );
    expect(nextHour.allowed).toBe(true);
    expect(nextHour.hourlyCount).toBe(1);
    expect(nextHour.dailyCount).toBe(HOURLY_LIMIT + 1);
  });

  it("enforces the daily per-IP quota across multiple hours", async () => {
    const kv = createMemoryKv();
    const dayStart = Math.floor(1_760_000_000_000 / 86_400_000) * 86_400_000;

    for (let i = 0; i < DAILY_LIMIT; i++) {
      const hourOffset = Math.floor(i / HOURLY_LIMIT) * 3_600_000;
      const res = await checkAndIncrementIpQuota(
        kv,
        "203.0.113.11",
        dayStart + hourOffset,
      );
      expect(res.allowed).toBe(true);
    }

    const blocked = await checkAndIncrementIpQuota(
      kv,
      "203.0.113.11",
      dayStart + 4 * 3_600_000,
    );
    expect(blocked.allowed).toBe(false);
    expect(blocked.dailyCount).toBe(DAILY_LIMIT);
    expect(blocked.reason).toBe("daily");
  });

  it("enforces the global daily quota across distinct IPs and resets next UTC day", async () => {
    const kv = createMemoryKv();
    const dayStart = Math.floor(1_760_000_000_000 / 86_400_000) * 86_400_000;

    for (let i = 0; i < GLOBAL_DAILY_LIMIT; i++) {
      const ip = `198.51.100.${i + 1}`;
      const res = await checkAndIncrementIpQuota(kv, ip, dayStart + 60_000);
      expect(res.allowed).toBe(true);
      expect(res.globalDailyCount).toBe(i + 1);
    }

    const blocked = await checkAndIncrementIpQuota(
      kv,
      "203.0.113.99",
      dayStart + 60_000,
    );
    expect(blocked.allowed).toBe(false);
    expect(blocked.reason).toBe("global_daily");
    expect(blocked.globalDailyCount).toBe(GLOBAL_DAILY_LIMIT);
    expect(blocked.retryAfterSec).toBeGreaterThan(0);

    // Rejected request must not have incremented the new IP's quota or global count.
    const nextDay = await checkAndIncrementIpQuota(
      kv,
      "203.0.113.99",
      dayStart + 86_400_000 + 1000,
    );
    expect(nextDay.allowed).toBe(true);
    expect(nextDay.globalDailyCount).toBe(1);
    expect(nextDay.hourlyCount).toBe(1);
  });

  it("fails closed when Turnstile secret is missing and verifies strictly when configured", async () => {
    expect(await verifyTurnstileToken(undefined, "", "1.2.3.4")).toBe(false);
    expect(await verifyTurnstileToken("secret", "   ", "1.2.3.4")).toBe(false);
    expect(
      await verifyTurnstileToken("secret", "x".repeat(2049), "1.2.3.4"),
    ).toBe(false);

    const okFetch = (async () =>
      new Response(
        JSON.stringify({
          success: true,
          action: "generate_chart",
          hostname: "stepcov.net",
        }),
        { status: 200 },
      )) as unknown as typeof fetch;
    expect(
      await verifyTurnstileToken("secret", "valid-token", "1.2.3.4", okFetch, {
        expectedAction: "generate_chart",
        expectedHostnames: new Set(["StepCOV.net", "www.stepcov.net"]),
      }),
    ).toBe(true);
    expect(
      await verifyTurnstileToken("   ", "valid-token", "1.2.3.4", okFetch),
    ).toBe(false);
    const missingMetaFetch = (async () =>
      new Response(JSON.stringify({ success: true }), { status: 200 })) as unknown as typeof fetch;
    expect(
      await verifyTurnstileToken("secret", "valid-token", "1.2.3.4", missingMetaFetch, {
        expectedAction: "generate_chart",
        expectedHostnames: new Set(["stepcov.net"]),
      }),
    ).toBe(false);
    expect(
      await verifyTurnstileToken("secret", "valid-token", "1.2.3.4", okFetch, {
        expectedAction: "wrong_action",
        expectedHostnames: new Set(["stepcov.net"]),
      }),
    ).toBe(false);
    expect(
      await verifyTurnstileToken("secret", "valid-token", "1.2.3.4", okFetch, {
        expectedAction: "generate_chart",
        expectedHostnames: new Set(["other.example"]),
      }),
    ).toBe(false);
    expect(
      await verifyTurnstileToken("secret", "valid-token", "1.2.3.4", okFetch, {
        expectedHostnames: new Set(),
      }),
    ).toBe(false);

    const badFetch = (async () =>
      new Response(JSON.stringify({ success: false }), { status: 200 })) as unknown as typeof fetch;
    expect(
      await verifyTurnstileToken("secret", "bad-token", "1.2.3.4", badFetch),
    ).toBe(false);

    const errFetch = (async () => {
      throw new Error("network down");
    }) as unknown as typeof fetch;
    expect(
      await verifyTurnstileToken("secret", "valid-token", "1.2.3.4", errFetch),
    ).toBe(false);
  });

  it("fails closed when KV is missing and enforces poll per-minute rate limits", async () => {
    expect((await checkAndIncrementIpQuota(undefined, "1.2.3.4")).allowed).toBe(false);
    expect((await checkPollIpRate(undefined, "1.2.3.4")).allowed).toBe(false);

    const kv = createMemoryKv();
    const baseMs = 1_760_000_000_000;
    for (let i = 0; i < POLL_MINUTE_LIMIT; i++) {
      expect((await checkPollIpRate(kv, "203.0.113.20", baseMs)).allowed).toBe(true);
    }
    const blocked = await checkPollIpRate(kv, "203.0.113.20", baseMs);
    expect(blocked.allowed).toBe(false);
    expect(blocked.retryAfterSec).toBeGreaterThan(0);
  });
});

describe("Cloudflare Worker jobs handlers (/api/jobs & /api/jobs/:id)", () => {
  it("fails closed with 503 when UPLOAD_ENABLED is not true or guards are missing", async () => {
    const req = new Request("https://stepcov.net/api/jobs", {
      method: "POST",
      body: new Uint8Array([0x4f, 0x67, 0x67, 0x53]),
    });
    expect(
      (await handleJobCreate(req, fullJobsEnv({ UPLOAD_ENABLED: undefined }))).status,
    ).toBe(503);
    expect(
      (await handleJobCreate(req, fullJobsEnv({ TURNSTILE_SECRET_KEY: undefined }))).status,
    ).toBe(503);
    expect(
      (await handleJobCreate(req, fullJobsEnv({ TURNSTILE_HOSTNAMES: "   " }))).status,
    ).toBe(503);
    expect(
      (await handleJobCreate(req, fullJobsEnv({ RATE_LIMIT_KV: undefined }))).status,
    ).toBe(503);
    expect(
      (
        await handleJobPoll(
          new Request("https://stepcov.net/api/jobs/fc_valid_1234"),
          { MODAL_INGRESS_URL: "https://modal.example", MODAL_API_SECRET: "s" },
          "fc_valid_1234",
        )
      ).status,
    ).toBe(503);
    expect(
      (
        await handleJobPoll(
          new Request("https://stepcov.net/api/jobs/fc_valid_1234"),
          {
            UPLOAD_ENABLED: "true",
            MODAL_INGRESS_URL: "https://modal.example",
            MODAL_API_SECRET: "s",
          },
          "fc_valid_1234",
        )
      ).status,
    ).toBe(503);
  });

  it("rejects cross-origin posts, malformed Content-Length, oversized payloads, and missing Turnstile tokens", async () => {
    const env = fullJobsEnv();

    const crossOriginReq = new Request("https://stepcov.net/api/jobs", {
      method: "POST",
      headers: { Origin: "https://evil.example" },
      body: new Uint8Array([1, 2, 3, 4]),
    });
    expect((await handleJobCreate(crossOriginReq, env)).status).toBe(403);

    const badLenReq = new Request("https://stepcov.net/api/jobs", {
      method: "POST",
      headers: { "Content-Length": "100abc" },
      body: new Uint8Array([1, 2, 3, 4]),
    });
    expect((await handleJobCreate(badLenReq, env)).status).toBe(400);

    const bigReq = new Request("https://stepcov.net/api/jobs", {
      method: "POST",
      headers: { "Content-Length": String(MAX_AUDIO_BYTES + 1) },
      body: new Uint8Array([1, 2, 3, 4]),
    });
    expect((await handleJobCreate(bigReq, env)).status).toBe(413);

    const noTokenReq = new Request("https://stepcov.net/api/jobs", {
      method: "POST",
      body: new Uint8Array([0x4f, 0x67, 0x67, 0x53]),
    });
    expect((await handleJobCreate(noTokenReq, env)).status).toBe(403);
  });

  it("returns 413 when a chunked stream without Content-Length exceeds 25 MB", async () => {
    const env = fullJobsEnv();

    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        if (String(url).includes("turnstile")) {
          return new Response(
            JSON.stringify({
              success: true,
              action: "generate_chart",
              hostname: "stepcov.net",
            }),
            { status: 200 },
          );
        }
        const reader = (init?.body as ReadableStream<Uint8Array>).getReader();
        try {
          while (true) {
            const { done } = await reader.read();
            if (done) break;
          }
        } catch (cause) {
          throw new TypeError("fetch failed", { cause });
        }
        return new Response("{}", { status: 200 });
      }),
    );

    const chunk = new Uint8Array(6 * 1024 * 1024);
    let sent = 0;
    const oversizedStream = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (sent >= 5) {
          controller.close();
          return;
        }
        sent += 1;
        controller.enqueue(chunk);
      },
    });
    const chunkedReq = new Request("https://stepcov.net/api/jobs", {
      method: "POST",
      headers: { "X-Turnstile-Token": "valid-token" },
      body: oversizedStream,
      ...({ duplex: "half" } as Record<string, unknown>),
    });
    const res = await handleJobCreate(chunkedReq, env);
    expect(res.status).toBe(413);
  });

  it("enforces KV rate limits with 429 + Retry-After and forwards Bearer auth on success", async () => {
    const env = fullJobsEnv({
      MODAL_INGRESS_URL: "https://modal.example/",
      MODAL_API_SECRET: "modal-token-xyz",
    });

    const capturedAuth: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        if (String(url).includes("turnstile")) {
          return new Response(
            JSON.stringify({
              success: true,
              action: "generate_chart",
              hostname: "stepcov.net",
            }),
            { status: 200 },
          );
        }
        const hdrs = new Headers(init?.headers);
        capturedAuth.push(hdrs.get("Authorization") || "");
        return new Response(JSON.stringify({ job_id: "fc-12345", status: "queued" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }),
    );

    for (let i = 0; i < HOURLY_LIMIT; i++) {
      const req = new Request("https://stepcov.net/api/jobs", {
        method: "POST",
        headers: {
          "CF-Connecting-IP": "198.51.100.7",
          "X-Turnstile-Token": "valid-token",
          "X-Audio-Filename": "track.ogg",
        },
        body: new Uint8Array([0x4f, 0x67, 0x67, 0x53]),
      });
      const res = await handleJobCreate(req, env);
      expect(res.status).toBe(200);
      expect(res.headers.get("X-Content-Type-Options")).toBe("nosniff");
    }
    expect(capturedAuth).toEqual(Array(HOURLY_LIMIT).fill("Bearer modal-token-xyz"));

    const limitedReq = new Request("https://stepcov.net/api/jobs", {
      method: "POST",
      headers: {
        "CF-Connecting-IP": "198.51.100.7",
        "X-Turnstile-Token": "valid-token",
      },
      body: new Uint8Array([0x4f, 0x67, 0x67, 0x53]),
    });
    const limited = await handleJobCreate(limitedReq, env);
    expect(limited.status).toBe(429);
    expect(Number(limited.headers.get("Retry-After"))).toBeGreaterThan(0);

    // Pre-fill global daily counter to verify distinct IP gets global-capacity 429 message.
    const dayBucket = Math.floor(Date.now() / 86_400_000);
    await (env.RATE_LIMIT_KV as unknown as MinimalKV).put(
      `rl:g:d:${dayBucket}`,
      String(GLOBAL_DAILY_LIMIT),
    );
    const globalLimited = await handleJobCreate(
      new Request("https://stepcov.net/api/jobs", {
        method: "POST",
        headers: {
          "CF-Connecting-IP": "198.51.100.88",
          "X-Turnstile-Token": "valid-token",
        },
        body: new Uint8Array([0x4f, 0x67, 0x67, 0x53]),
      }),
      env,
    );
    expect(globalLimited.status).toBe(429);
    expect(Number(globalLimited.headers.get("Retry-After"))).toBeGreaterThan(0);
    const globalBody = (await globalLimited.json()) as { error?: string };
    expect(globalBody.error).toContain("midnight UTC");
  });

  it("validates job_id, returns 405 on unsupported methods, and handles upstream JSON and non-JSON errors", async () => {
    const env: JobPollEnv = {
      UPLOAD_ENABLED: "true",
      RATE_LIMIT_KV: createMemoryKv() as unknown as KVNamespace,
      MODAL_INGRESS_URL: "https://modal.example",
      MODAL_API_SECRET: "modal-token-xyz",
    };
    expect(
      (
        await handleJobPoll(
          new Request("https://stepcov.net/api/jobs/bad"),
          env,
          "../bad",
        )
      ).status,
    ).toBe(400);

    const post405 = await handleJobCreate(
      new Request("https://stepcov.net/api/jobs", { method: "GET" }),
      fullJobsEnv(),
    );
    expect(post405.status).toBe(405);
    expect(post405.headers.get("Allow")).toBe("POST");

    const get405 = await handleJobPoll(
      new Request("https://stepcov.net/api/jobs/fc_valid_1234", {
        method: "POST",
      }),
      env,
      "fc_valid_1234",
    );
    expect(get405.status).toBe(405);
    expect(get405.headers.get("Allow")).toBe("GET");

    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(JSON.stringify({ status: "running", stage: 2 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );
    const okRes = await handleJobPoll(
      new Request("https://stepcov.net/api/jobs/fc_valid_1234"),
      env,
      "fc_valid_1234",
    );
    expect(okRes.status).toBe(200);
    expect(await okRes.json()).toEqual({ status: "running", stage: 2 });

    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response("<html>502 Bad Gateway</html>", {
          status: 502,
          headers: { "Content-Type": "text/html" },
        }),
      ),
    );
    const htmlErrRes = await handleJobPoll(
      new Request("https://stepcov.net/api/jobs/fc_valid_1234"),
      env,
      "fc_valid_1234",
    );
    expect(htmlErrRes.status).toBe(502);
    expect(htmlErrRes.headers.get("Content-Type")).toContain("application/json");
  });
});
