import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import worker, { type WorkerEnv } from "../worker/index";

function makeExecCtx(): ExecutionContext {
  return {
    waitUntil: vi.fn(),
    passThroughOnException: vi.fn(),
    props: {},
  } as unknown as ExecutionContext;
}

function makeEnv(
  overrides: Partial<WorkerEnv> = {},
): { env: WorkerEnv; assetsFetch: ReturnType<typeof vi.fn> } {
  const assetsFetch = vi.fn(
    async (req: Request) =>
      new Response(`asset:${new URL(req.url).pathname}`, { status: 200 }),
  );
  const env: WorkerEnv = {
    ASSETS: { fetch: assetsFetch } as unknown as Fetcher,
    ...overrides,
  };
  return { env, assetsFetch };
}

function expectSecurityHeaders(res: Response): void {
  expect(res.headers.get("X-Content-Type-Options")).toBe("nosniff");
  expect(res.headers.get("X-Frame-Options")).toBe("DENY");
  expect(res.headers.get("Referrer-Policy")).toBe(
    "strict-origin-when-cross-origin",
  );
  expect(res.headers.get("Permissions-Policy")).toBe(
    "camera=(), microphone=(), geolocation=()",
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("Cloudflare Worker entrypoint (worker/index.ts)", () => {
  it("routes GET/HEAD /api/download/:platform (incl. trailing slash & case) and guards methods", async () => {
    const exeBytes = new Uint8Array([0x4d, 0x5a, 0x90, 0x00]);
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: RequestInit) =>
        new Response(init?.method === "HEAD" ? null : exeBytes, {
          status: 200,
          headers: { "Content-Length": String(exeBytes.byteLength) },
        }),
      ),
    );
    const { env } = makeEnv();
    const ctx = makeExecCtx();

    const getRes = await worker.fetch(
      new Request("https://stepcov.net/api/download/Windows/"),
      env,
      ctx,
    );
    expect(getRes.status).toBe(200);
    expect(getRes.headers.get("Content-Type")).toBe(
      "application/vnd.microsoft.portable-executable",
    );
    expect(getRes.headers.get("Content-Disposition")).toContain(
      "StepCOVNet-Setup-",
    );
    expectSecurityHeaders(getRes);

    const headRes = await worker.fetch(
      new Request("https://stepcov.net/api/download/macos", { method: "HEAD" }),
      env,
      ctx,
    );
    expect(headRes.status).toBe(200);
    expect(headRes.body).toBeNull();
    expect(headRes.headers.get("Content-Type")).toBe(
      "application/x-apple-diskimage",
    );
    expectSecurityHeaders(headRes);

    const linuxHeadRes = await worker.fetch(
      new Request("https://stepcov.net/api/download/linux", { method: "HEAD" }),
      env,
      ctx,
    );
    expect(linuxHeadRes.status).toBe(200);
    expect(linuxHeadRes.headers.get("Content-Type")).toBe(
      "application/x-executable",
    );
    expectSecurityHeaders(linuxHeadRes);

    const postRes = await worker.fetch(
      new Request("https://stepcov.net/api/download/linux", { method: "POST" }),
      env,
      ctx,
    );
    expect(postRes.status).toBe(405);
    expect(postRes.headers.get("Allow")).toContain("GET");
    expectSecurityHeaders(postRes);

    const optionsRes = await worker.fetch(
      new Request("https://stepcov.net/api/download/linux", {
        method: "OPTIONS",
      }),
      env,
      ctx,
    );
    expect(optionsRes.status).toBe(405);
    expectSecurityHeaders(optionsRes);

    const encodedSlash = await worker.fetch(
      new Request("https://stepcov.net/api/download/windows%2Fextra"),
      env,
      ctx,
    );
    expect(encodedSlash.status).toBe(404);
    expectSecurityHeaders(encodedSlash);

    const badEnc = await worker.fetch(
      new Request("https://stepcov.net/api/download/%ZZ"),
      env,
      ctx,
    );
    expect(badEnc.status).toBe(400);
    expectSecurityHeaders(badEnc);
  });

  it("routes /api/jobs and /api/jobs/:id (incl. trailing slash, happy-path poll, and 405 guards)", async () => {
    const { env } = makeEnv();
    const ctx = makeExecCtx();

    const postJobs = await worker.fetch(
      new Request("https://stepcov.net/api/jobs/", { method: "POST" }),
      env,
      ctx,
    );
    expect(postJobs.status).toBe(503);
    expectSecurityHeaders(postJobs);

    const getJobs = await worker.fetch(
      new Request("https://stepcov.net/api/jobs", { method: "GET" }),
      env,
      ctx,
    );
    expect(getJobs.status).toBe(405);
    expect(getJobs.headers.get("Allow")).toBe("POST");
    expectSecurityHeaders(getJobs);

    const getJob = await worker.fetch(
      new Request("https://stepcov.net/api/jobs/test-job-123/"),
      env,
      ctx,
    );
    expect(getJob.status).toBe(503);
    expectSecurityHeaders(getJob);

    const postJob = await worker.fetch(
      new Request("https://stepcov.net/api/jobs/test-job-123", {
        method: "POST",
      }),
      env,
      ctx,
    );
    expect(postJob.status).toBe(405);
    expect(postJob.headers.get("Allow")).toBe("GET");
    expectSecurityHeaders(postJob);

    const badJobEnc = await worker.fetch(
      new Request("https://stepcov.net/api/jobs/%ZZ"),
      env,
      ctx,
    );
    expect(badJobEnc.status).toBe(400);
    expectSecurityHeaders(badJobEnc);

    // Configured-env forwarding test for GET /api/jobs/:id
    const kv = {
      get: vi.fn(async () => null),
      put: vi.fn(async () => undefined),
    } as unknown as KVNamespace;
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(JSON.stringify({ status: "queued" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );
    const { env: liveEnv } = makeEnv({
      UPLOAD_ENABLED: "true",
      MODAL_INGRESS_URL: "https://modal.example",
      MODAL_API_SECRET: "secret",
      RATE_LIMIT_KV: kv,
    });

    const okJob = await worker.fetch(
      new Request("https://stepcov.net/api/jobs/job_1234", {
        headers: { "CF-Connecting-IP": "198.51.100.1" },
      }),
      liveEnv,
      ctx,
    );
    expect(okJob.status).toBe(200);
    expect(await okJob.json()).toEqual({ status: "queued" });
    expectSecurityHeaders(okJob);

    const slashJob = await worker.fetch(
      new Request("https://stepcov.net/api/jobs/bad%2Fid"),
      liveEnv,
      ctx,
    );
    expect(slashJob.status).toBe(400);
    expectSecurityHeaders(slashJob);
  });

  it("returns 404 JSON for bare /api, /api/, and nested unknown API routes; delegates static routes to ASSETS", async () => {
    const { env, assetsFetch } = makeEnv();
    const ctx = makeExecCtx();

    for (const path of [
      "/api",
      "/api/",
      "/api/unknown",
      "/api/jobs/a/b",
      "/api/download/windows/extra",
    ]) {
      const res = await worker.fetch(
        new Request(`https://stepcov.net${path}`),
        env,
        ctx,
      );
      expect(res.status, path).toBe(404);
      expectSecurityHeaders(res);
    }

    const headUnknown = await worker.fetch(
      new Request("https://stepcov.net/api/unknown", { method: "HEAD" }),
      env,
      ctx,
    );
    expect(headUnknown.status).toBe(404);
    expect(headUnknown.body).toBeNull();
    expectSecurityHeaders(headUnknown);
    expect(assetsFetch).not.toHaveBeenCalled();

    const staticRes = await worker.fetch(
      new Request("https://stepcov.net/download"),
      env,
      ctx,
    );
    expect(staticRes.status).toBe(200);
    expect(await staticRes.text()).toBe("asset:/download");
    expect(assetsFetch).toHaveBeenCalledTimes(1);
  });

  it("catches unexpected API errors and returns structured 500 JSON", async () => {
    const errSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    const kv = {
      get: vi.fn(async () => {
        throw new Error("kv boom");
      }),
      put: vi.fn(),
    } as unknown as KVNamespace;
    const { env } = makeEnv({
      UPLOAD_ENABLED: "true",
      MODAL_INGRESS_URL: "https://modal.example",
      MODAL_API_SECRET: "secret",
      RATE_LIMIT_KV: kv,
    });
    const res = await worker.fetch(
      new Request("https://stepcov.net/api/jobs/job_1234", {
        headers: { "CF-Connecting-IP": "198.51.100.2" },
      }),
      env,
      makeExecCtx(),
    );
    expect(res.status).toBe(500);
    expect(await res.json()).toEqual({ error: "Internal server error." });
    expectSecurityHeaders(res);
    expect(errSpy).toHaveBeenCalledTimes(1);
  });

  it("keeps wrangler.jsonc Static Assets & observability settings aligned with canonical URLs", () => {
    const raw = readFileSync(resolve(process.cwd(), "wrangler.jsonc"), "utf8");
    const cfg = JSON.parse(raw) as {
      observability?: { enabled?: boolean; traces?: { enabled?: boolean } };
      assets?: {
        html_handling?: string;
        not_found_handling?: string;
        run_worker_first?: string[];
      };
    };
    expect(cfg.observability?.enabled).toBe(true);
    expect(cfg.observability?.traces?.enabled).toBe(true);
    expect(cfg.assets?.html_handling).toBe("drop-trailing-slash");
    expect(cfg.assets?.not_found_handling).toBe("404-page");
    expect(cfg.assets?.run_worker_first).toEqual(
      expect.arrayContaining(["/api", "/api/*"]),
    );
  });
});
