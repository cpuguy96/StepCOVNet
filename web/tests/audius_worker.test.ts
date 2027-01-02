import { afterEach, describe, expect, it, vi } from "vitest";
import worker, { type WorkerEnv } from "../worker/index";
import { readAudioForCacheLookup } from "../worker/lib/chartCache";
import {
  checkReadBurstLimit,
  isSafeAudiusTrackId,
  isSafePublicHttpsUrl,
  normalizeAudiusTrack,
  parseAudiusWebUrl,
  resetReadBurstBucketsForTests,
} from "../worker/routes/audius";

function makeExecCtx(): { ctx: ExecutionContext; pending: Promise<unknown>[] } {
  const pending: Promise<unknown>[] = [];
  const ctx = {
    waitUntil: vi.fn((p: Promise<unknown>) => {
      pending.push(p);
    }),
    passThroughOnException: vi.fn(),
    props: {},
  } as unknown as ExecutionContext;
  return { ctx, pending };
}

function makeMemoryKv(): {
  kv: KVNamespace;
  store: Map<string, string>;
} {
  const store = new Map<string, string>();
  const kv = {
    get: vi.fn(async (key: string) => store.get(key) ?? null),
    put: vi.fn(async (key: string, value: string) => {
      store.set(key, value);
    }),
    delete: vi.fn(async (key: string) => {
      store.delete(key);
    }),
  } as unknown as KVNamespace;
  return { kv, store };
}

function makeEnv(
  overrides: Partial<WorkerEnv> = {},
): {
  env: WorkerEnv;
  rateStore: Map<string, string>;
  cacheStore: Map<string, string>;
} {
  const rate = makeMemoryKv();
  const cache = makeMemoryKv();
  const env: WorkerEnv = {
    ASSETS: {
      fetch: vi.fn(async () => new Response("asset", { status: 200 })),
    } as unknown as Fetcher,
    UPLOAD_ENABLED: "true",
    MODAL_INGRESS_URL: "https://modal.example",
    MODAL_API_SECRET: "super-secret-token",
    TURNSTILE_SECRET_KEY: "turnstile-secret",
    TURNSTILE_HOSTNAMES: "stepcov.net,www.stepcov.net",
    CHART_CACHE_PRESET_VERSION: "2026.12.30-fast-itgpt-kdmv2",
    RATE_LIMIT_KV: rate.kv,
    CHART_CACHE_KV: cache.kv,
    ...overrides,
  };
  return { env, rateStore: rate.store, cacheStore: cache.store };
}

const SAMPLE_RAW_TRACK = {
  id: "vqA5JXm",
  title: "Golden Skin",
  genre: "Electronic",
  duration: 199,
  bpm: 127,
  permalink: "/Gorbunoffofficial/golden-skin",
  is_streamable: true,
  is_stream_gated: false,
  is_available: true,
  is_delete: false,
  access: { stream: true, download: false },
  artwork: {
    "150x150": "https://cdn.example.com/art/150x150.jpg",
  },
  user: {
    name: "Alexander Gorbunoff",
    handle: "Gorbunoffofficial",
  },
};

afterEach(() => {
  resetReadBurstBucketsForTests();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("Audius URL validation, SSRF guards, and track normalization", () => {
  it("validates track IDs and canonicalizes only direct audius.co song URLs", () => {
    expect(isSafeAudiusTrackId("vqA5JXm")).toBe(true);
    expect(isSafeAudiusTrackId("../bad")).toBe(false);
    expect(isSafeAudiusTrackId("")).toBe(false);

    expect(parseAudiusWebUrl("https://audius.co/artist/my-song?ref=1")).toBe(
      "https://audius.co/artist/my-song",
    );
    expect(parseAudiusWebUrl("www.audius.co/artist/my-song")).toBe(
      "https://audius.co/artist/my-song",
    );
    expect(parseAudiusWebUrl("https://audius.co/artist")).toBeNull();
    expect(parseAudiusWebUrl("https://audius.co/artist/playlist/mix")).toBeNull();
    expect(parseAudiusWebUrl("https://youtube.com/watch?v=abc")).toBeNull();
    expect(parseAudiusWebUrl("https://user:pass@audius.co/a/b")).toBeNull();
  });

  it("blocks private, loopback, trailing-dot, self-origin, IP-literal, credentialed, and non-HTTPS URLs", () => {
    expect(isSafePublicHttpsUrl("https://api.audius.co/v1/tracks/vqA5JXm")).toBe(
      true,
    );
    expect(
      isSafePublicHttpsUrl(
        "https://validator.abc.r2.cloudflarestorage.com/obj/1",
      ),
    ).toBe(true);
    expect(isSafePublicHttpsUrl("http://api.audius.co/v1/tracks")).toBe(false);
    expect(isSafePublicHttpsUrl("https://169.254.169.254/latest")).toBe(false);
    expect(isSafePublicHttpsUrl("https://169.254.169.254./latest")).toBe(false);
    expect(isSafePublicHttpsUrl("https://127.0.0.1/stream")).toBe(false);
    expect(isSafePublicHttpsUrl("https://127.0.0.1./stream")).toBe(false);
    expect(isSafePublicHttpsUrl("https://[::1]/stream")).toBe(false);
    expect(isSafePublicHttpsUrl("https://localhost/stream")).toBe(false);
    expect(isSafePublicHttpsUrl("https://localhost./stream")).toBe(false);
    expect(isSafePublicHttpsUrl("https://internal.local/stream")).toBe(false);
    expect(isSafePublicHttpsUrl("https://internal.local./stream")).toBe(false);
    expect(isSafePublicHttpsUrl("https://meta.internal./stream")).toBe(false);
    expect(isSafePublicHttpsUrl("https://host.arpa./stream")).toBe(false);
    expect(isSafePublicHttpsUrl("https://api.audius.co:8443/stream")).toBe(false);
    expect(isSafePublicHttpsUrl("https://a:b@api.audius.co/stream")).toBe(false);
    expect(
      isSafePublicHttpsUrl("https://stepcov.net/api/audius/trending", "stepcov.net"),
    ).toBe(false);
    expect(
      isSafePublicHttpsUrl("https://stepcov.net./api/audius/trending", "stepcov.net"),
    ).toBe(false);
  });

  it("normalizes tracks, respects stream gating, rejects protocol-relative permalinks, flags >6m tracks, and strips unsafe artwork", () => {
    const ok = normalizeAudiusTrack(SAMPLE_RAW_TRACK);
    expect(ok).not.toBeNull();
    expect(ok!.playable).toBe(true);
    expect(ok!.tooLong).toBe(false);
    expect(ok!.track.stream_url).toBe(
      "https://api.audius.co/v1/tracks/vqA5JXm/stream?app_name=StepCOVNet",
    );
    expect(ok!.track.permalink_url).toBe(
      "https://audius.co/Gorbunoffofficial/golden-skin",
    );

    const gated = normalizeAudiusTrack({
      ...SAMPLE_RAW_TRACK,
      is_stream_gated: true,
      permalink: "//evil.example/phish",
      artwork: { "150x150": "http://127.0.0.1/evil.jpg" },
    });
    expect(gated!.playable).toBe(false);
    expect(gated!.track.artwork_url).toBeNull();
    expect(gated!.track.permalink_url).toBe("https://audius.co");

    const longMix = normalizeAudiusTrack({
      ...SAMPLE_RAW_TRACK,
      duration: 3295,
    });
    expect(longMix!.tooLong).toBe(true);
  });
});

describe("Audius Worker API routes (worker/routes/audius.ts)", () => {
  it("serves GET /api/audius/trending filtered to playable <=6m tracks with KV cache flags", async () => {
    const { env, cacheStore } = makeEnv();
    const { ctx } = makeExecCtx();

    cacheStore.set(
      "audius:v1:vqA5JXm",
      JSON.stringify({
        sm_text: "#TITLE:;\n#NOTES:\n",
        bpm: 127,
        duration_sec: 199,
        preset_version: "2026.12.30-fast-itgpt-kdmv2",
        cached_at: Date.now(),
      }),
    );

    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            data: [
              SAMPLE_RAW_TRACK,
              { ...SAMPLE_RAW_TRACK, id: "longMix1", title: "55m Mix", duration: 3300 },
              { ...SAMPLE_RAW_TRACK, id: "gated1", title: "Gated", is_stream_gated: true },
              { ...SAMPLE_RAW_TRACK, id: "fresh2", title: "Neon Pulse", duration: 185 },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      ),
    );

    const res = await worker.fetch(
      new Request("https://stepcov.net/api/audius/trending?genre=Electronic"),
      env,
      ctx,
    );
    expect(res.status).toBe(200);
    expect(res.headers.get("X-Content-Type-Options")).toBe("nosniff");
    // Read-only browse endpoints must use zero RATE_LIMIT_KV writes (preserves Workers Free 1k/day quota)
    expect(env.RATE_LIMIT_KV!.put).not.toHaveBeenCalled();

    const crossSite = await worker.fetch(
      new Request("https://stepcov.net/api/audius/trending?genre=Electronic", {
        headers: { "Sec-Fetch-Site": "cross-site" },
      }),
      env,
      ctx,
    );
    expect(crossSite.status).toBe(403);

    // Per-isolate burst limiter blocks abusive >90/min bursts with 0 KV writes
    const buckets = new Map<string, { bucket: number; count: number }>();
    const baseMs = 1_700_000_000_000;
    for (let i = 0; i < 90; i++) {
      expect(checkReadBurstLimit("198.51.100.5", baseMs, buckets).allowed).toBe(
        true,
      );
    }
    const over = checkReadBurstLimit("198.51.100.5", baseMs, buckets);
    expect(over.allowed).toBe(false);
    expect(over.retryAfterSec).toBeGreaterThan(0);
    // Next minute window resets cleanly
    expect(
      checkReadBurstLimit("198.51.100.5", baseMs + 60_000, buckets).allowed,
    ).toBe(true);
    const body = (await res.json()) as {
      genre: string;
      tracks: Array<{ id: string; cached: boolean }>;
    };
    expect(body.genre).toBe("Electronic");
    expect(body.tracks.map((t) => ({ id: t.id, cached: t.cached }))).toEqual([
      { id: "vqA5JXm", cached: true },
      { id: "fresh2", cached: false },
    ]);

    const badMethod = await worker.fetch(
      new Request("https://stepcov.net/api/audius/trending", { method: "POST" }),
      env,
      ctx,
    );
    expect(badMethod.status).toBe(405);
  });

  it("handles GET /api/audius/search and GET /api/audius/resolve validation & errors", async () => {
    const { env } = makeEnv();
    const { ctx } = makeExecCtx();

    const emptySearch = await worker.fetch(
      new Request("https://stepcov.net/api/audius/search?q="),
      env,
      ctx,
    );
    expect(emptySearch.status).toBe(400);

    const nonAudiusResolve = await worker.fetch(
      new Request(
        "https://stepcov.net/api/audius/resolve?url=https://youtube.com/watch?v=dQw4w9WgXcQ",
      ),
      env,
      ctx,
    );
    expect(nonAudiusResolve.status).toBe(400);

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/v1/resolve")) {
          return new Response(
            JSON.stringify({
              data: { ...SAMPLE_RAW_TRACK, duration: 420 },
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        return new Response(
          JSON.stringify({ data: [SAMPLE_RAW_TRACK] }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }),
    );

    const searchOk = await worker.fetch(
      new Request("https://stepcov.net/api/audius/search?q=golden"),
      env,
      ctx,
    );
    expect(searchOk.status).toBe(200);
    const searchBody = (await searchOk.json()) as {
      tracks: Array<{ id: string }>;
    };
    expect(searchBody.tracks).toHaveLength(1);
    expect(searchBody.tracks[0].id).toBe("vqA5JXm");

    const tooLongResolve = await worker.fetch(
      new Request(
        "https://stepcov.net/api/audius/resolve?url=https://audius.co/Gorbunoffofficial/golden-skin",
      ),
      env,
      ctx,
    );
    expect(tooLongResolve.status).toBe(422);
  });

  it("serves instant cached charts on GET /api/audius/chart/:id and misses on stale preset version", async () => {
    const { env, cacheStore } = makeEnv();
    const { ctx } = makeExecCtx();

    const miss = await worker.fetch(
      new Request("https://stepcov.net/api/audius/chart/vqA5JXm"),
      env,
      ctx,
    );
    expect(miss.status).toBe(404);
    expect(miss.headers.get("X-StepCOVNet-Cache")).toBe("MISS");

    cacheStore.set(
      "audius:v1:vqA5JXm",
      JSON.stringify({
        sm_text: "#TITLE:;\n#BPM:127;\n#NOTES:\n0000\n",
        bpm: 127,
        duration_sec: 199,
        preset_version: "2026.12.30-fast-itgpt-kdmv2",
        cached_at: Date.now(),
      }),
    );

    const hit = await worker.fetch(
      new Request(
        "https://stepcov.net/api/audius/chart/vqA5JXm?title=Golden%20Skin",
      ),
      env,
      ctx,
    );
    expect(hit.status).toBe(200);
    expect(hit.headers.get("X-StepCOVNet-Cache")).toBe("HIT");
    const hitBody = (await hit.json()) as {
      status: string;
      sm_text: string;
      bpm: number;
      cached: boolean;
    };
    expect(hitBody.status).toBe("completed");
    expect(hitBody.sm_text).toContain("#TITLE:Golden Skin;");
    expect(hitBody.bpm).toBe(127);
    expect(hitBody.cached).toBe(true);

    // Preset upgrade invalidates old cached Audius entry cleanly
    cacheStore.set("meta:preset_version", "2027.01.02-fast-v3");
    const stale = await worker.fetch(
      new Request("https://stepcov.net/api/audius/chart/vqA5JXm"),
      env,
      ctx,
    );
    expect(stale.status).toBe(404);
  });

  it("streams uncached Audius audio to Modal on POST /api/audius/jobs and caches by both SHA-256 and track ID upon poll completion", async () => {
    const { env, cacheStore } = makeEnv();
    const { ctx, pending } = makeExecCtx();

    const mp3Bytes = new Uint8Array([0x49, 0x44, 0x33, 0x03, 0x00, 0x01, 0x02, 0x03]);

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("turnstile/v0/siteverify")) {
          return new Response(
            JSON.stringify({
              success: true,
              action: "generate_chart",
              hostname: "stepcov.net",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (url.includes("/v1/tracks/vqA5JXm/stream")) {
          return new Response(null, {
            status: 302,
            headers: {
              Location: "https://creatornode.audius.co/tracks/cidstream/abc",
            },
          });
        }
        if (url === "https://creatornode.audius.co/tracks/cidstream/abc") {
          return new Response(null, {
            status: 307,
            headers: {
              Location: "https://validator.test.r2.cloudflarestorage.com/abc",
            },
          });
        }
        if (url === "https://validator.test.r2.cloudflarestorage.com/abc") {
          return new Response(mp3Bytes, {
            status: 200,
            headers: {
              "Content-Type": "audio/mpeg",
              "Content-Length": String(mp3Bytes.byteLength),
            },
          });
        }
        if (url.includes("/v1/tracks/vqA5JXm?")) {
          return new Response(JSON.stringify({ data: SAMPLE_RAW_TRACK }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        if (url === "https://modal.example/jobs" && init?.method === "POST") {
          const auth = new Headers(init.headers).get("Authorization");
          expect(auth).toBe("Bearer super-secret-token");
          return new Response(
            JSON.stringify({ job_id: "modal_job_audius_1", status: "queued" }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (url === "https://modal.example/jobs/modal_job_audius_1") {
          return new Response(
            JSON.stringify({
              status: "completed",
              sm_text: "#TITLE:Golden Skin;\n#MUSIC:tmp.mp3;\n#NOTES:\n1000\n",
              bpm: 127,
              duration_sec: 199,
              preset_version: "2026.12.30-fast-itgpt-kdmv2",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        throw new Error(`Unexpected fetch URL: ${url}`);
      }),
    );

    const createRes = await worker.fetch(
      new Request("https://stepcov.net/api/audius/jobs", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Origin: "https://stepcov.net",
          "CF-Connecting-IP": "198.51.100.42",
          "X-Turnstile-Token": "valid-token",
        },
        body: JSON.stringify({ track_id: "vqA5JXm", title: "Golden Skin" }),
      }),
      env,
      ctx,
    );
    expect(createRes.status).toBe(200);
    expect(createRes.headers.get("X-StepCOVNet-Cache")).toBe("MISS");
    const created = (await createRes.json()) as { job_id: string };
    expect(created.job_id).toBe("modal_job_audius_1");

    await Promise.all(pending.splice(0));
    expect(cacheStore.has("jmeta:v1:modal_job_audius_1")).toBe(true);

    // Polling GET /api/jobs/:id writes BOTH audius:v1:<trackId> and chart:v1:<sha256>
    const pollRes = await worker.fetch(
      new Request("https://stepcov.net/api/jobs/modal_job_audius_1", {
        headers: { "CF-Connecting-IP": "198.51.100.42" },
      }),
      env,
      ctx,
    );
    expect(pollRes.status).toBe(200);
    await Promise.all(pending.splice(0));

    expect(cacheStore.has("audius:v1:vqA5JXm")).toBe(true);
    const shaKeys = Array.from(cacheStore.keys()).filter((k) =>
      k.startsWith("chart:v1:"),
    );
    expect(shaKeys).toHaveLength(1);

    // Subsequent GET /api/audius/chart/vqA5JXm is now an instant cache HIT
    const instantRes = await worker.fetch(
      new Request(
        "https://stepcov.net/api/audius/chart/vqA5JXm?title=Golden%20Skin",
      ),
      env,
      ctx,
    );
    expect(instantRes.status).toBe(200);
    expect(instantRes.headers.get("X-StepCOVNet-Cache")).toBe("HIT");
  });

  it("blocks SSRF redirect targets during Audius stream fetch on POST /api/audius/jobs", async () => {
    const { env } = makeEnv();
    const { ctx } = makeExecCtx();

    const fetchSpy = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("turnstile/v0/siteverify")) {
        return new Response(
          JSON.stringify({
            success: true,
            action: "generate_chart",
            hostname: "stepcov.net",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/v1/tracks/vqA5JXm/stream")) {
        return new Response(null, {
          status: 302,
          headers: {
            Location: "https://169.254.169.254/latest/meta-data/",
          },
        });
      }
      if (url.includes("/v1/tracks/vqA5JXm?")) {
        return new Response(JSON.stringify({ data: SAMPLE_RAW_TRACK }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      throw new Error(`SSRF target should never be fetched: ${url}`);
    });
    vi.stubGlobal("fetch", fetchSpy);

    const res = await worker.fetch(
      new Request("https://stepcov.net/api/audius/jobs", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Origin: "https://stepcov.net",
          "CF-Connecting-IP": "198.51.100.77",
          "X-Turnstile-Token": "valid-token",
        },
        body: JSON.stringify({ track_id: "vqA5JXm" }),
      }),
      env,
      ctx,
    );
    expect(res.status).toBe(502);
    expect(
      fetchSpy.mock.calls.some(([u]) => String(u).includes("169.254.169.254")),
    ).toBe(false);
  });

  it("enforces fail-closed 503, cross-origin 403, bounded chunked JSON 413, pre-stream quota peek 429, and SHA-256 cache aliasing", async () => {
    // 1. Fail-closed 503 when UPLOAD_ENABLED !== "true"
    const { env: disabledEnv } = makeEnv({ UPLOAD_ENABLED: "false" });
    const { ctx: ctx1 } = makeExecCtx();
    expect(
      (
        await worker.fetch(
          new Request("https://stepcov.net/api/audius/trending"),
          disabledEnv,
          ctx1,
        )
      ).status,
    ).toBe(503);
    expect(
      (
        await worker.fetch(
          new Request("https://stepcov.net/api/audius/jobs", {
            method: "POST",
            body: JSON.stringify({ track_id: "vqA5JXm" }),
          }),
          disabledEnv,
          ctx1,
        )
      ).status,
    ).toBe(503);

    // 2. Cross-origin POST rejected with 403
    const { env, rateStore, cacheStore } = makeEnv();
    const { ctx, pending } = makeExecCtx();
    const xOrigin = await worker.fetch(
      new Request("https://stepcov.net/api/audius/jobs", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Origin: "https://evil.example",
        },
        body: JSON.stringify({ track_id: "vqA5JXm" }),
      }),
      env,
      ctx,
    );
    expect(xOrigin.status).toBe(403);

    // 3. Oversized chunked JSON body (no Content-Length) rejected with 413
    const bigStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new Uint8Array(5000).fill(0x61));
        controller.close();
      },
    });
    const oversized = await worker.fetch(
      new Request("https://stepcov.net/api/audius/jobs", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Origin: "https://stepcov.net",
        },
        body: bigStream,
        duplex: "half",
      } as RequestInit),
      env,
      ctx,
    );
    expect(oversized.status).toBe(413);

    // 4. Quota-exhausted caller gets 429 BEFORE any Audius metadata/stream fetch
    const nowBucket = Math.floor(Date.now() / 3_600_000);
    rateStore.set(`rl:h:203.0.113.9:${nowBucket}`, "5");
    const fetchSpy = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("turnstile/v0/siteverify")) {
        return new Response(
          JSON.stringify({
            success: true,
            action: "generate_chart",
            hostname: "stepcov.net",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      throw new Error(`Should not fetch upstream when quota exhausted: ${url}`);
    });
    vi.stubGlobal("fetch", fetchSpy);

    const quotaRes = await worker.fetch(
      new Request("https://stepcov.net/api/audius/jobs", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Origin: "https://stepcov.net",
          "CF-Connecting-IP": "203.0.113.9",
          "X-Turnstile-Token": "valid-token",
        },
        body: JSON.stringify({ track_id: "vqA5JXm" }),
      }),
      env,
      ctx,
    );
    expect(quotaRes.status).toBe(429);
    expect(fetchSpy).toHaveBeenCalledTimes(1); // Turnstile only; zero Audius ingress

    // 5. SHA-256 audio cache hit returns instant HIT and aliases to audius:v1:<trackId> without calling Modal
    const audioBytes = new Uint8Array([0x49, 0x44, 0x33, 0x04, 0x05, 0x06]);
    const digestBuf = await crypto.subtle.digest("SHA-256", audioBytes);
    const shaHex = Array.from(new Uint8Array(digestBuf))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
    cacheStore.set(
      `chart:v1:${shaHex}`,
      JSON.stringify({
        sm_text: "#TITLE:;\n#NOTES:\n0100\n",
        bpm: 127,
        duration_sec: 199,
        preset_version: "2026.12.30-fast-itgpt-kdmv2",
        cached_at: Date.now(),
      }),
    );

    const shaFetchSpy = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("turnstile/v0/siteverify")) {
        return new Response(
          JSON.stringify({
            success: true,
            action: "generate_chart",
            hostname: "stepcov.net",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/v1/tracks/vqA5JXm/stream")) {
        return new Response(audioBytes, {
          status: 200,
          headers: {
            "Content-Type": "audio/mpeg",
            "Content-Length": String(audioBytes.byteLength),
          },
        });
      }
      if (url.includes("/v1/tracks/vqA5JXm?")) {
        return new Response(JSON.stringify({ data: SAMPLE_RAW_TRACK }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      throw new Error(`Modal should not be called on SHA-256 hit: ${url}`);
    });
    vi.stubGlobal("fetch", shaFetchSpy);

    const shaHitRes = await worker.fetch(
      new Request("https://stepcov.net/api/audius/jobs", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Origin: "https://stepcov.net",
          "CF-Connecting-IP": "198.51.100.88",
          "X-Turnstile-Token": "valid-token",
        },
        body: JSON.stringify({ track_id: "vqA5JXm" }),
      }),
      env,
      ctx,
    );
    expect(shaHitRes.status).toBe(200);
    expect(shaHitRes.headers.get("X-StepCOVNet-Cache")).toBe("HIT");
    await Promise.all(pending.splice(0));
    expect(cacheStore.has("audius:v1:vqA5JXm")).toBe(true);
  });

  it("rejects 0-byte streams, non-audio streams, >5 redirect hops, and non-stalling spillover zero-length chunks", async () => {
    const { env } = makeEnv();
    const { ctx } = makeExecCtx();

    const makeTurnstileFetch = (streamHandler: () => Response) =>
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("turnstile/v0/siteverify")) {
          return new Response(
            JSON.stringify({
              success: true,
              action: "generate_chart",
              hostname: "stepcov.net",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (url.includes("/v1/tracks/vqA5JXm/stream")) {
          return streamHandler();
        }
        if (url.includes("/v1/tracks/vqA5JXm?")) {
          return new Response(JSON.stringify({ data: SAMPLE_RAW_TRACK }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        return streamHandler();
      });

    // 0-byte stream -> 502
    vi.stubGlobal(
      "fetch",
      makeTurnstileFetch(
        () =>
          new Response(new Uint8Array(0), {
            status: 200,
            headers: { "Content-Type": "audio/mpeg", "Content-Length": "0" },
          }),
      ),
    );
    const emptyRes = await worker.fetch(
      new Request("https://stepcov.net/api/audius/jobs", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Origin: "https://stepcov.net",
          "CF-Connecting-IP": "198.51.100.91",
          "X-Turnstile-Token": "valid-token",
        },
        body: JSON.stringify({ track_id: "vqA5JXm" }),
      }),
      env,
      ctx,
    );
    expect(emptyRes.status).toBe(502);

    // Non-audio Content-Type -> 422
    vi.stubGlobal(
      "fetch",
      makeTurnstileFetch(
        () =>
          new Response("<html>not audio</html>", {
            status: 200,
            headers: { "Content-Type": "text/html" },
          }),
      ),
    );
    const htmlRes = await worker.fetch(
      new Request("https://stepcov.net/api/audius/jobs", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Origin: "https://stepcov.net",
          "CF-Connecting-IP": "198.51.100.92",
          "X-Turnstile-Token": "valid-token",
        },
        body: JSON.stringify({ track_id: "vqA5JXm" }),
      }),
      env,
      ctx,
    );
    expect(htmlRes.status).toBe(422);

    // Infinite redirect loop (>5 hops) -> 502
    vi.stubGlobal(
      "fetch",
      makeTurnstileFetch(
        () =>
          new Response(null, {
            status: 302,
            headers: { Location: "https://creatornode.audius.co/loop" },
          }),
      ),
    );
    const loopRes = await worker.fetch(
      new Request("https://stepcov.net/api/audius/jobs", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Origin: "https://stepcov.net",
          "CF-Connecting-IP": "198.51.100.93",
          "X-Turnstile-Token": "valid-token",
        },
        body: JSON.stringify({ track_id: "vqA5JXm" }),
      }),
      env,
      ctx,
    );
    expect(loopRes.status).toBe(502);

    // readAudioForCacheLookup spillover stream handles zero-length intermediate chunks cleanly without stalling
    const chunks = [
      new Uint8Array([1, 2, 3, 4]),
      new Uint8Array([5, 6, 7, 8]),
      new Uint8Array(0),
      new Uint8Array([9, 10]),
    ];
    let idx = 0;
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (idx < chunks.length) {
          controller.enqueue(chunks[idx++]);
        } else {
          controller.close();
        }
      },
    });
    const read = await readAudioForCacheLookup(body, null, 6, 100);
    expect(read.kind).toBe("stream_passthrough");
    if (read.kind === "stream_passthrough") {
      const reader = read.stream.getReader();
      const collected: number[] = [];
      while (true) {
        const step = await reader.read();
        if (step.done) break;
        collected.push(...step.value);
      }
      expect(collected).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    }
  });
});
