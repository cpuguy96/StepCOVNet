import { afterEach, describe, expect, it, vi } from "vitest";
import worker from "../worker/index";
import {
  DESKTOP_TURNSTILE_ACTION,
  handleDesktopJobCreate,
  handleDesktopJobPoll,
  isLoopbackDesktopOrigin,
} from "../worker/routes/desktopJobs";
import type { JobsEnv } from "../worker/routes/jobs";

class MemoryKv {
  store = new Map<string, string>();
  async get(key: string): Promise<string | null> {
    return this.store.get(key) ?? null;
  }
  async put(key: string, value: string): Promise<void> {
    this.store.set(key, value);
  }
}

function makeEnv(overrides: Partial<JobsEnv> = {}): JobsEnv {
  return {
    UPLOAD_ENABLED: "true",
    RATE_LIMIT_KV: new MemoryKv() as unknown as KVNamespace,
    MODAL_INGRESS_URL: "https://modal.example.com",
    MODAL_API_SECRET: "modal-secret-token",
    TURNSTILE_SECRET_KEY: "ts-secret",
    TURNSTILE_HOSTNAMES: "stepcov.net,www.stepcov.net",
    ...overrides,
  };
}

describe("Desktop Online Worker routes (/api/desktop/jobs & /desktop-verify)", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("allows only loopback http://127.0.0.1 and http://localhost origins", () => {
    expect(isLoopbackDesktopOrigin("http://127.0.0.1:41234")).toBe(true);
    expect(isLoopbackDesktopOrigin("http://localhost:5173")).toBe(true);
    expect(isLoopbackDesktopOrigin("http://127.0.0.1:1")).toBe(true);
    expect(isLoopbackDesktopOrigin("http://127.0.0.1:65535")).toBe(true);
    expect(isLoopbackDesktopOrigin("http://127.0.0.1")).toBe(true);
    expect(isLoopbackDesktopOrigin("http://localhost")).toBe(true);
    expect(isLoopbackDesktopOrigin("  http://localhost:8080  ")).toBe(true);
    expect(isLoopbackDesktopOrigin("https://evil.example.com")).toBe(false);
    expect(isLoopbackDesktopOrigin("https://localhost:5173")).toBe(false);
    expect(isLoopbackDesktopOrigin("http://127.0.0.1.evil.com")).toBe(false);
    expect(isLoopbackDesktopOrigin("http://127.0.0.1:8080/path")).toBe(false);
    expect(isLoopbackDesktopOrigin("http://127.0.0.1:")).toBe(false);
    expect(isLoopbackDesktopOrigin("http://127.0.0.1:0")).toBe(false);
    expect(isLoopbackDesktopOrigin("http://127.0.0.1:080")).toBe(false);
    expect(isLoopbackDesktopOrigin("http://127.0.0.1:65536")).toBe(false);
    expect(isLoopbackDesktopOrigin("http://127.0.0.1:99999")).toBe(false);
    expect(isLoopbackDesktopOrigin("http://127.0.0.1:123456")).toBe(false);
  });

  it("rejects non-loopback CORS origins and handles preflight OPTIONS", async () => {
    const env = makeEnv();
    const badOriginReq = new Request("https://stepcov.net/api/desktop/jobs", {
      method: "POST",
      headers: { Origin: "https://evil.example.com" },
      body: new Uint8Array([1, 2, 3]),
    });
    const badRes = await handleDesktopJobCreate(badOriginReq, env);
    expect(badRes.status).toBe(403);

    const badOpt = await handleDesktopJobCreate(
      new Request("https://stepcov.net/api/desktop/jobs", {
        method: "OPTIONS",
        headers: { Origin: "https://evil.example.com" },
      }),
      env,
    );
    expect(badOpt.status).toBe(403);

    const goodOpt = await handleDesktopJobCreate(
      new Request("https://stepcov.net/api/desktop/jobs", {
        method: "OPTIONS",
        headers: { Origin: "http://127.0.0.1:50123" },
      }),
      env,
    );
    expect(goodOpt.status).toBe(204);
    expect(goodOpt.headers.get("Access-Control-Allow-Origin")).toBe(
      "http://127.0.0.1:50123",
    );
    expect(goodOpt.headers.get("Access-Control-Allow-Headers")).toContain(
      "X-Turnstile-Token",
    );
  });

  it("verifies Turnstile action=desktop_generate, enforces KV quota, and proxies to Modal", async () => {
    const env = makeEnv();
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input, init) => {
        const url = typeof input === "string" ? input : input.toString();
        if (url.includes("challenges.cloudflare.com/turnstile")) {
          return new Response(
            JSON.stringify({
              success: true,
              action: DESKTOP_TURNSTILE_ACTION,
              hostname: "stepcov.net",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (url === "https://modal.example.com/jobs") {
          const hdrs = new Headers(init?.headers);
          expect(hdrs.get("Authorization")).toBe("Bearer modal-secret-token");
          expect(hdrs.get("X-Audio-Filename")).toBe("track.mp3");
          return new Response(JSON.stringify({ job_id: "desk_job_1234" }), {
            status: 202,
            headers: { "Content-Type": "application/json" },
          });
        }
        if (url === "https://modal.example.com/jobs/desk_job_1234") {
          return new Response(
            JSON.stringify({
              status: "completed",
              sm_text: "#TITLE:Cloud;\n#BPMS:0=120;\n",
              bpm: 120,
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        throw new Error(`Unexpected fetch URL: ${url}`);
      });

    // Native desktop Python backend sends no Origin header.
    const createRes = await handleDesktopJobCreate(
      new Request("https://stepcov.net/api/desktop/jobs", {
        method: "POST",
        headers: {
          "Content-Type": "audio/mpeg",
          "X-Audio-Filename": "track.mp3",
          "X-Song-Title": "Cloud",
          "X-Turnstile-Token": "valid-ts-token",
          "CF-Connecting-IP": "198.51.100.22",
        },
        body: new Uint8Array([0x49, 0x44, 0x33, 0x03]),
      }),
      env,
    );
    expect(createRes.status).toBe(202);
    expect(await createRes.json()).toEqual({ job_id: "desk_job_1234" });

    const pollRes = await handleDesktopJobPoll(
      new Request("https://stepcov.net/api/desktop/jobs/desk_job_1234", {
        method: "GET",
        headers: { "CF-Connecting-IP": "198.51.100.22" },
      }),
      env,
      "desk_job_1234",
    );
    expect(pollRes.status).toBe(200);
    const pollJson = (await pollRes.json()) as { status: string; bpm: number };
    expect(pollJson.status).toBe("completed");
    expect(pollJson.bpm).toBe(120);
    expect(fetchSpy).toHaveBeenCalledTimes(3);
  });

  it("blocks invalid Turnstile tokens and oversized Content-Length", async () => {
    const env = makeEnv();
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ success: false }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const bigRes = await handleDesktopJobCreate(
      new Request("https://stepcov.net/api/desktop/jobs", {
        method: "POST",
        headers: { "Content-Length": String(30 * 1024 * 1024) },
        body: new Uint8Array([1, 2, 3]),
      }),
      env,
    );
    expect(bigRes.status).toBe(413);

    const badTs = await handleDesktopJobCreate(
      new Request("https://stepcov.net/api/desktop/jobs", {
        method: "POST",
        headers: {
          "X-Turnstile-Token": "bad",
          "CF-Connecting-IP": "198.51.100.23",
        },
        body: new Uint8Array([1, 2, 3]),
      }),
      env,
    );
    expect(badTs.status).toBe(403);

    const disabledRes = await handleDesktopJobCreate(
      new Request("https://stepcov.net/api/desktop/jobs", {
        method: "POST",
        headers: { "CF-Connecting-IP": "198.51.100.24" },
        body: new Uint8Array([1, 2, 3]),
      }),
      makeEnv({ UPLOAD_ENABLED: "false" }),
    );
    expect(disabledRes.status).toBe(503);

    const wrongMethod = await handleDesktopJobCreate(
      new Request("https://stepcov.net/api/desktop/jobs", { method: "DELETE" }),
      env,
    );
    expect(wrongMethod.status).toBe(405);

    const badJobId = await handleDesktopJobPoll(
      new Request("https://stepcov.net/api/desktop/jobs/..bad!"),
      env,
      "..bad!",
    );
    expect(badJobId.status).toBe(400);
  });

  it("serves /desktop-verify with loopback frame-ancestors CSP and strips X-Frame-Options", async () => {
    const env = {
      ...makeEnv(),
      ASSETS: {
        fetch: async () =>
          new Response("<html>desktop-verify</html>", {
            status: 200,
            headers: {
              "Content-Type": "text/html; charset=utf-8",
              "X-Frame-Options": "DENY",
            },
          }),
      } as unknown as Fetcher,
    };

    const res = await worker.fetch(
      new Request("https://stepcov.net/desktop-verify?origin=http://127.0.0.1:41000"),
      env,
      {} as ExecutionContext,
    );
    expect(res.status).toBe(200);
    expect(res.headers.get("X-Frame-Options")).toBeNull();
    expect(res.headers.get("Content-Security-Policy")).toContain(
      "frame-ancestors http://127.0.0.1:* http://localhost:* https://stepcov.net",
    );
    expect(res.headers.get("Cache-Control")).toBe("no-store");
  });

  it("cancels unconsumed non-JSON upstream bodies on create and poll", async () => {
    const env = makeEnv();
    const createCancel = vi.fn().mockResolvedValue(undefined);
    const pollCancel = vi.fn().mockResolvedValue(undefined);
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("challenges.cloudflare.com/turnstile")) {
        return new Response(
          JSON.stringify({
            success: true,
            action: DESKTOP_TURNSTILE_ACTION,
            hostname: "stepcov.net",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "https://modal.example.com/jobs") {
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

    const createRes = await handleDesktopJobCreate(
      new Request("https://stepcov.net/api/desktop/jobs", {
        method: "POST",
        headers: {
          "X-Turnstile-Token": "valid-ts",
          "CF-Connecting-IP": "198.51.100.30",
        },
        body: new Uint8Array([1, 2, 3]),
      }),
      env,
    );
    expect(createRes.status).toBe(503);
    expect(createCancel).toHaveBeenCalledTimes(1);

    const pollRes = await handleDesktopJobPoll(
      new Request("https://stepcov.net/api/desktop/jobs/desk_job_999", {
        headers: { "CF-Connecting-IP": "198.51.100.30" },
      }),
      env,
      "desk_job_999",
    );
    expect(pollRes.status).toBe(502);
    expect(pollCancel).toHaveBeenCalledTimes(1);
  });

  it("trims whitespace secrets, rejects empty buffered uploads before quota, and maps 3xx upstream redirects to 502", async () => {
    for (const badOverride of [
      { MODAL_INGRESS_URL: "   " },
      { MODAL_API_SECRET: "   " },
      { TURNSTILE_SECRET_KEY: "   " },
    ] satisfies Array<Partial<JobsEnv>>) {
      expect(
        (
          await handleDesktopJobCreate(
            new Request("https://stepcov.net/api/desktop/jobs", {
              method: "POST",
              body: new Uint8Array([1, 2, 3]),
            }),
            makeEnv(badOverride),
          )
        ).status,
      ).toBe(503);
    }
    for (const badPollOverride of [
      { MODAL_INGRESS_URL: "   " },
      { MODAL_API_SECRET: "   " },
    ] satisfies Array<Partial<JobsEnv>>) {
      expect(
        (
          await handleDesktopJobPoll(
            new Request("https://stepcov.net/api/desktop/jobs/desk_job_1"),
            makeEnv(badPollOverride),
            "desk_job_1",
          )
        ).status,
      ).toBe(503);
    }

    // 0-byte buffered upload with CHART_CACHE_KV rejects with 400 before touching quota or Modal
    const rateKv = new MemoryKv();
    const cacheKv = new MemoryKv();
    const envWithCache = makeEnv({
      RATE_LIMIT_KV: rateKv as unknown as KVNamespace,
      CHART_CACHE_KV: cacheKv as unknown as KVNamespace,
      MODAL_INGRESS_URL: "  https://modal.example.com/  ",
      MODAL_API_SECRET: "  modal-secret-token  ",
      TURNSTILE_SECRET_KEY: "  ts-secret  ",
    });
    const redirectCancelCreate = vi.fn().mockResolvedValue(undefined);
    const redirectCancelPoll = vi.fn().mockResolvedValue(undefined);
    const modalFetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input, init) => {
        const url = typeof input === "string" ? input : input.toString();
        if (url.includes("challenges.cloudflare.com/turnstile")) {
          const form = new URLSearchParams(String(init?.body ?? ""));
          expect(form.get("secret")).toBe("ts-secret");
          return new Response(
            JSON.stringify({
              success: true,
              action: DESKTOP_TURNSTILE_ACTION,
              hostname: "stepcov.net",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        const hdrs = new Headers(init?.headers);
        expect(hdrs.get("Authorization")).toBe("Bearer modal-secret-token");
        if (url === "https://modal.example.com/jobs") {
          return {
            ok: false,
            status: 302,
            headers: new Headers({
              "Content-Type": "APPLICATION/JSON",
              Location: "https://login.example.com",
            }),
            body: { cancel: redirectCancelCreate },
          } as unknown as Response;
        }
        return {
          ok: false,
          status: 307,
          headers: new Headers({ "Content-Type": "application/json" }),
          body: { cancel: redirectCancelPoll },
        } as unknown as Response;
      });

    const emptyStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.close();
      },
    });
    const emptyRes = await handleDesktopJobCreate(
      new Request("https://stepcov.net/api/desktop/jobs", {
        method: "POST",
        headers: {
          "X-Turnstile-Token": "valid-ts",
          "CF-Connecting-IP": "198.51.100.88",
        },
        body: emptyStream,
        // @ts-expect-error Node Fetch requires duplex for ReadableStream bodies
        duplex: "half",
      }),
      envWithCache,
    );
    expect(emptyRes.status).toBe(400);
    expect(rateKv.store.size).toBe(0);
    expect(modalFetchSpy).toHaveBeenCalledTimes(1); // Only Turnstile; never Modal

    const redirectCreate = await handleDesktopJobCreate(
      new Request("https://stepcov.net/api/desktop/jobs", {
        method: "POST",
        headers: {
          "X-Turnstile-Token": "valid-ts",
          "CF-Connecting-IP": "198.51.100.88",
        },
        body: new Uint8Array([1, 2, 3]),
      }),
      envWithCache,
    );
    expect(redirectCreate.status).toBe(502);
    expect(redirectCancelCreate).toHaveBeenCalledTimes(1);

    const redirectPoll = await handleDesktopJobPoll(
      new Request("https://stepcov.net/api/desktop/jobs/desk_job_redir", {
        headers: { "CF-Connecting-IP": "198.51.100.88" },
      }),
      envWithCache,
      "desk_job_redir",
    );
    expect(redirectPoll.status).toBe(502);
    expect(redirectCancelPoll).toHaveBeenCalledTimes(1);
  });
});
