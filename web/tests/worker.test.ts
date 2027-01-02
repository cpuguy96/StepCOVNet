import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import worker, { type WorkerEnv } from "../worker/index";
import { parseByteRange } from "../worker/routes/media";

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

  it("keeps wrangler.jsonc Static Assets, observability, and Microsoft Store settings aligned", async () => {
    const raw = readFileSync(resolve(process.cwd(), "wrangler.jsonc"), "utf8");
    const cfg = JSON.parse(raw) as {
      observability?: { enabled?: boolean; traces?: { enabled?: boolean } };
      vars?: {
        MS_STORE_PRODUCT_ID?: string;
        UPLOAD_ENABLED?: string;
        MODAL_INGRESS_URL?: string;
        TURNSTILE_HOSTNAMES?: string;
        CHART_CACHE_PRESET_VERSION?: string;
      };
      kv_namespaces?: Array<{ binding?: string; id?: string }>;
      assets?: {
        html_handling?: string;
        not_found_handling?: string;
        run_worker_first?: string[];
      };
    };
    const fastPreset = JSON.parse(
      readFileSync(
        resolve(process.cwd(), "..", "configs", "generation", "fast.json"),
        "utf8",
      ),
    ) as { version?: string };
    expect(cfg.observability?.enabled).toBe(true);
    expect(cfg.observability?.traces?.enabled).toBe(true);
    expect(cfg.vars?.MS_STORE_PRODUCT_ID).toBe("9PM43QZT7GFH");
    expect(cfg.vars?.UPLOAD_ENABLED).toBe("true");
    expect(cfg.vars?.CHART_CACHE_PRESET_VERSION).toBe(fastPreset.version);
    // MODAL_INGRESS_URL is secret-managed via Cloudflare Worker secrets (never committed in wrangler.jsonc)
    expect(cfg.vars?.MODAL_INGRESS_URL).toBeUndefined();
    expect(cfg.vars?.TURNSTILE_HOSTNAMES).toBe("stepcov.net,www.stepcov.net");
    expect(cfg.kv_namespaces).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          binding: "RATE_LIMIT_KV",
          id: expect.stringMatching(/^[0-9a-f]{32}$/),
        }),
        expect.objectContaining({
          binding: "CHART_CACHE_KV",
          id: expect.stringMatching(/^[0-9a-f]{32}$/),
        }),
      ]),
    );
    expect(cfg.assets?.html_handling).toBe("drop-trailing-slash");
    expect(cfg.assets?.not_found_handling).toBe("404-page");
    expect(cfg.assets?.run_worker_first).toEqual(
      expect.arrayContaining(["/api", "/api/*", "/samples/*.mp3"]),
    );

    const downloadPage = readFileSync(
      resolve(process.cwd(), "src/pages/download.astro"),
      "utf8",
    );
    expect(downloadPage).toContain(
      `PUBLIC_MS_STORE_PRODUCT_ID ?? "${cfg.vars?.MS_STORE_PRODUCT_ID}"`,
    );

    const fetchMock = vi.fn(async () =>
      new Response(new Uint8Array([0x4d, 0x5a]), { status: 200 }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const { env } = makeEnv({
      MS_STORE_PRODUCT_ID: cfg.vars?.MS_STORE_PRODUCT_ID,
    });
    const ctx = makeExecCtx();

    const storeRes = await worker.fetch(
      new Request("https://stepcov.net/api/download/windows"),
      env,
      ctx,
    );
    expect(storeRes.status).toBe(302);
    expect(storeRes.headers.get("Location")).toBe(
      "https://get.microsoft.com/installer/download/9PM43QZT7GFH?referrer=appbadge&launch=true&mode=mini",
    );
    expect(storeRes.headers.get("X-StepCOVNet-Distribution")).toBe(
      "microsoft-store",
    );
    expectSecurityHeaders(storeRes);
    expect(fetchMock).not.toHaveBeenCalled();

    const exeRes = await worker.fetch(
      new Request("https://stepcov.net/api/download/windows?format=exe"),
      env,
      ctx,
    );
    expect(exeRes.status).toBe(200);
    expectSecurityHeaders(exeRes);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("serves /samples/*.mp3 with Accept-Ranges and RFC 9110 206 Partial Content for timeline scrubbing", async () => {
    const mp3Payload = new Uint8Array(100);
    for (let i = 0; i < mp3Payload.length; i++) mp3Payload[i] = i;
    const assetsFetch = vi.fn(async (req: Request) => {
      if (new URL(req.url).pathname === "/samples/missing.mp3") {
        return new Response("Not Found", { status: 404 });
      }
      return new Response(mp3Payload, {
        status: 200,
        headers: {
          "Content-Type": "audio/mpeg",
          "Content-Encoding": "gzip",
          ETag: '"test-etag"',
        },
      });
    });
    const env: WorkerEnv = {
      ASSETS: { fetch: assetsFetch } as unknown as Fetcher,
    };
    const ctx = makeExecCtx();

    // Full GET includes Accept-Ranges: bytes, strips Content-Encoding, sets default Cache-Control
    const fullRes = await worker.fetch(
      new Request("https://stepcov.net/samples/cyberpunk-moonlight.mp3"),
      env,
      ctx,
    );
    expect(fullRes.status).toBe(200);
    expect(fullRes.headers.get("Accept-Ranges")).toBe("bytes");
    expect(fullRes.headers.get("Content-Length")).toBe("100");
    expect(fullRes.headers.get("Content-Encoding")).toBeNull();
    expect(fullRes.headers.get("Cache-Control")).toBe("public, max-age=604800");
    expect(new Uint8Array(await fullRes.arrayBuffer())).toEqual(mp3Payload);
    expectSecurityHeaders(fullRes);

    // HEAD (with and without Range) returns headers and null body
    const headRes = await worker.fetch(
      new Request("https://stepcov.net/samples/cyberpunk-moonlight.mp3", {
        method: "HEAD",
      }),
      env,
      ctx,
    );
    expect(headRes.status).toBe(200);
    expect(headRes.body).toBeNull();
    expect(headRes.headers.get("Accept-Ranges")).toBe("bytes");
    expect(headRes.headers.get("Content-Length")).toBe("100");
    expectSecurityHeaders(headRes);

    const headRangeRes = await worker.fetch(
      new Request("https://stepcov.net/samples/cyberpunk-moonlight.mp3", {
        method: "HEAD",
        headers: { Range: "bytes=0-9" },
      }),
      env,
      ctx,
    );
    expect(headRangeRes.status).toBe(206);
    expect(headRangeRes.body).toBeNull();
    expect(headRangeRes.headers.get("Content-Range")).toBe("bytes 0-9/100");
    expect(headRangeRes.headers.get("Content-Length")).toBe("10");
    expectSecurityHeaders(headRangeRes);

    // Range: bytes=10-19 returns 206 + exact 10-byte slice
    const sliceRes = await worker.fetch(
      new Request("https://stepcov.net/samples/cyberpunk-moonlight.mp3", {
        headers: { Range: "bytes=10-19" },
      }),
      env,
      ctx,
    );
    expect(sliceRes.status).toBe(206);
    expect(sliceRes.headers.get("Accept-Ranges")).toBe("bytes");
    expect(sliceRes.headers.get("Content-Range")).toBe("bytes 10-19/100");
    expect(sliceRes.headers.get("Content-Length")).toBe("10");
    expect(new Uint8Array(await sliceRes.arrayBuffer())).toEqual(
      mp3Payload.subarray(10, 20),
    );
    expectSecurityHeaders(sliceRes);

    // Open-ended range bytes=90- and suffix range bytes=-5
    const openRes = await worker.fetch(
      new Request("https://stepcov.net/samples/cyberpunk-moonlight.mp3", {
        headers: { Range: "bytes=90-" },
      }),
      env,
      ctx,
    );
    expect(openRes.status).toBe(206);
    expect(openRes.headers.get("Content-Range")).toBe("bytes 90-99/100");
    expect(new Uint8Array(await openRes.arrayBuffer())).toEqual(
      mp3Payload.subarray(90, 100),
    );

    const suffixRes = await worker.fetch(
      new Request("https://stepcov.net/samples/cyberpunk-moonlight.mp3", {
        headers: { Range: "bytes=-5" },
      }),
      env,
      ctx,
    );
    expect(suffixRes.status).toBe(206);
    expect(suffixRes.headers.get("Content-Range")).toBe("bytes 95-99/100");
    expect(new Uint8Array(await suffixRes.arrayBuffer())).toEqual(
      mp3Payload.subarray(95, 100),
    );

    // Syntactically invalid Range is ignored per RFC 9110 §14.2 (serves 200)
    const invalidSyntaxRes = await worker.fetch(
      new Request("https://stepcov.net/samples/cyberpunk-moonlight.mp3", {
        headers: { Range: "bytes=abc-def" },
      }),
      env,
      ctx,
    );
    expect(invalidSyntaxRes.status).toBe(200);
    expect(invalidSyntaxRes.headers.get("Content-Length")).toBe("100");
    expectSecurityHeaders(invalidSyntaxRes);

    // Unsatisfiable range returns 416
    const badRangeRes = await worker.fetch(
      new Request("https://stepcov.net/samples/cyberpunk-moonlight.mp3", {
        headers: { Range: "bytes=200-300" },
      }),
      env,
      ctx,
    );
    expect(badRangeRes.status).toBe(416);
    expect(badRangeRes.headers.get("Content-Range")).toBe("bytes */100");
    expectSecurityHeaders(badRangeRes);

    // 405 on POST and 404 pass-through on GET/HEAD missing file
    const postRes = await worker.fetch(
      new Request("https://stepcov.net/samples/cyberpunk-moonlight.mp3", {
        method: "POST",
      }),
      env,
      ctx,
    );
    expect(postRes.status).toBe(405);
    expect(postRes.headers.get("Allow")).toBe("GET, HEAD");
    expectSecurityHeaders(postRes);

    const missingRes = await worker.fetch(
      new Request("https://stepcov.net/samples/missing.mp3"),
      env,
      ctx,
    );
    expect(missingRes.status).toBe(404);
    expectSecurityHeaders(missingRes);

    const missingHeadRes = await worker.fetch(
      new Request("https://stepcov.net/samples/missing.mp3", {
        method: "HEAD",
      }),
      env,
      ctx,
    );
    expect(missingHeadRes.status).toBe(404);
    expect(missingHeadRes.body).toBeNull();
    expectSecurityHeaders(missingHeadRes);

    // Direct parseByteRange RFC 9110 edge cases
    expect(parseByteRange("bytes=0-999", 100)).toEqual({ start: 0, end: 99 });
    expect(parseByteRange("bytes=-999", 100)).toEqual({ start: 0, end: 99 });
    expect(parseByteRange(`bytes=0-${"9".repeat(400)}`, 100)).toEqual({
      start: 0,
      end: 99,
    });
    expect(parseByteRange(`bytes=-${"9".repeat(400)}`, 100)).toEqual({
      start: 0,
      end: 99,
    });
    expect(parseByteRange(`bytes=${"9".repeat(400)}-`, 100)).toBe(
      "unsatisfiable",
    );
    expect(parseByteRange("bytes=00000-00005", 100)).toEqual({
      start: 0,
      end: 5,
    });
    expect(parseByteRange("bytes=-0000", 100)).toBe("unsatisfiable");
    expect(parseByteRange("bytes=50-10", 100)).toBe("unsatisfiable");
    expect(parseByteRange("bytes=-0", 100)).toBe("unsatisfiable");
    expect(parseByteRange("bytes=0-0", 0)).toBe("unsatisfiable");
    expect(parseByteRange("bytes=0-10", Number.NaN)).toBe("unsatisfiable");
    expect(parseByteRange("bytes=0-10", Number.POSITIVE_INFINITY)).toBe(
      "unsatisfiable",
    );
    expect(parseByteRange("bytes=0-10", -5)).toBe("unsatisfiable");
    expect(parseByteRange("bytes=0-10", 12.5)).toBe("unsatisfiable");
    expect(parseByteRange("bytes=0-10", Number.MAX_SAFE_INTEGER + 1)).toBe(
      "unsatisfiable",
    );
    expect(
      parseByteRange(
        `bytes=${Number.MAX_SAFE_INTEGER - 1}-${Number.MAX_SAFE_INTEGER - 1}`,
        Number.MAX_SAFE_INTEGER,
      ),
    ).toEqual({
      start: Number.MAX_SAFE_INTEGER - 1,
      end: Number.MAX_SAFE_INTEGER - 1,
    });
    expect(parseByteRange("bytes=0-1, 2-3", 100)).toBeNull();
    expect(parseByteRange("items=0-10", 100)).toBeNull();
    expect(parseByteRange("bytes=-", 100)).toBeNull();
    expect(parseByteRange("bytes=1-2-3", 100)).toBeNull();

    // Uncompressed HEAD fast path uses Content-Length without buffering full MP3 bytes
    const headCancelSpy = vi.fn().mockRejectedValue(new Error("already closed"));
    const headArrayBufSpy = vi.fn(async () => {
      throw new Error("should not buffer body on uncompressed HEAD");
    });
    const headErrCancelSpy = vi.fn().mockRejectedValue(new Error("already locked"));
    const fastHeadEnv: WorkerEnv = {
      ASSETS: {
        fetch: vi.fn(async (req: Request) => {
          const path = new URL(req.url).pathname;
          if (path === "/samples/broken.mp3") {
            return {
              ok: false,
              status: 404,
              headers: new Headers(),
              body: { cancel: headErrCancelSpy },
            } as unknown as Response;
          }
          if (path === "/samples/bad-cl.mp3") {
            return new Response(new Uint8Array(64), {
              status: 200,
              headers: {
                "Content-Type": "audio/mpeg",
                "Content-Length": "12.5",
              },
            });
          }
          return {
            ok: true,
            status: 200,
            headers: new Headers({
              "Content-Type": "audio/mpeg",
              "Content-Length": "4096",
            }),
            body: { cancel: headCancelSpy },
            arrayBuffer: headArrayBufSpy,
          } as unknown as Response;
        }),
      } as unknown as Fetcher,
    };

    const fastHead = await worker.fetch(
      new Request("https://stepcov.net/samples/fast.mp3", {
        method: "HEAD",
        headers: { Range: "bytes=100-199" },
      }),
      fastHeadEnv,
      ctx,
    );
    expect(fastHead.status).toBe(206);
    expect(fastHead.body).toBeNull();
    expect(fastHead.headers.get("Content-Range")).toBe("bytes 100-199/4096");
    expect(fastHead.headers.get("Content-Length")).toBe("100");
    expect(headCancelSpy).toHaveBeenCalledTimes(1);
    expect(headArrayBufSpy).not.toHaveBeenCalled();

    // Non-exact Content-Length falls back to arrayBuffer() cleanly
    const badClHead = await worker.fetch(
      new Request("https://stepcov.net/samples/bad-cl.mp3", { method: "HEAD" }),
      fastHeadEnv,
      ctx,
    );
    expect(badClHead.status).toBe(200);
    expect(badClHead.headers.get("Content-Length")).toBe("64");

    const errHead = await worker.fetch(
      new Request("https://stepcov.net/samples/broken.mp3", { method: "HEAD" }),
      fastHeadEnv,
      ctx,
    );
    expect(errHead.status).toBe(404);
    expect(headErrCancelSpy).toHaveBeenCalledTimes(1);
  });
});
