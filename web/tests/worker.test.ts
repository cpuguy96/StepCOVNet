import { afterEach, describe, expect, it, vi } from "vitest";
import worker, { type WorkerEnv } from "../src/worker";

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

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Cloudflare Worker entrypoint (src/worker.ts)", () => {
  it("routes GET and HEAD /api/download/:platform and rejects POST with 405", async () => {
    const zipBytes = new Uint8Array([0x50, 0x4b, 0x03, 0x04]);
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: RequestInit) =>
        new Response(init?.method === "HEAD" ? null : zipBytes, {
          status: 200,
          headers: { "Content-Length": String(zipBytes.byteLength) },
        }),
      ),
    );
    const { env } = makeEnv();
    const ctx = makeExecCtx();

    const getRes = await worker.fetch(
      new Request("https://stepcov.net/api/download/windows"),
      env,
      ctx,
    );
    expect(getRes.status).toBe(200);
    expect(getRes.headers.get("Content-Type")).toBe("application/zip");

    const headRes = await worker.fetch(
      new Request("https://stepcov.net/api/download/macos", { method: "HEAD" }),
      env,
      ctx,
    );
    expect(headRes.status).toBe(200);

    const postRes = await worker.fetch(
      new Request("https://stepcov.net/api/download/linux", { method: "POST" }),
      env,
      ctx,
    );
    expect(postRes.status).toBe(405);

    const badEnc = await worker.fetch(
      new Request("https://stepcov.net/api/download/%ZZ"),
      env,
      ctx,
    );
    expect(badEnc.status).toBe(400);
  });

  it("routes /api/jobs and /api/jobs/:id with fail-closed defaults and 405 guards", async () => {
    const { env } = makeEnv();
    const ctx = makeExecCtx();

    const postJobs = await worker.fetch(
      new Request("https://stepcov.net/api/jobs", { method: "POST" }),
      env,
      ctx,
    );
    expect(postJobs.status).toBe(503);

    const getJobs = await worker.fetch(
      new Request("https://stepcov.net/api/jobs", { method: "GET" }),
      env,
      ctx,
    );
    expect(getJobs.status).toBe(405);

    const getJob = await worker.fetch(
      new Request("https://stepcov.net/api/jobs/test-job-123"),
      env,
      ctx,
    );
    expect(getJob.status).toBe(503);

    const postJob = await worker.fetch(
      new Request("https://stepcov.net/api/jobs/test-job-123", {
        method: "POST",
      }),
      env,
      ctx,
    );
    expect(postJob.status).toBe(405);

    const badJobEnc = await worker.fetch(
      new Request("https://stepcov.net/api/jobs/%ZZ"),
      env,
      ctx,
    );
    expect(badJobEnc.status).toBe(400);
  });

  it("returns 404 JSON for unknown /api/* routes and delegates static routes to ASSETS", async () => {
    const { env, assetsFetch } = makeEnv();
    const ctx = makeExecCtx();

    const unknownApi = await worker.fetch(
      new Request("https://stepcov.net/api/unknown"),
      env,
      ctx,
    );
    expect(unknownApi.status).toBe(404);
    expect(unknownApi.headers.get("X-Content-Type-Options")).toBe("nosniff");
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
});
