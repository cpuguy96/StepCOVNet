import { afterEach, describe, expect, it, vi } from "vitest";
import {
  cacheCompletedJobResult,
  isCachedJobId,
  lookupCachedChart,
  MAX_CACHEABLE_AUDIO_BYTES,
  personalizeCachedSm,
  readAudioForCacheLookup,
  recordPendingJobHash,
  resolveActivePresetVersion,
  resolveCachedJobPoll,
  sanitizeSmForCache,
} from "../worker/lib/chartCache";
import {
  DESKTOP_TURNSTILE_ACTION,
  handleDesktopJobCreate,
  handleDesktopJobPoll,
} from "../worker/routes/desktopJobs";
import {
  handleJobCreate,
  handleJobPoll,
  type JobsEnv,
} from "../worker/routes/jobs";
import {
  handleMobileJobCreate,
  handleMobileJobPoll,
  type MobileJobsEnv,
} from "../worker/routes/mobileJobs";

function createMemoryKv(): {
  kv: KVNamespace;
  store: Map<string, { value: string; ttl?: number }>;
} {
  const store = new Map<string, { value: string; ttl?: number }>();
  const kv = {
    async get(key: string) {
      return store.get(key)?.value ?? null;
    },
    async put(
      key: string,
      value: string,
      options?: { expirationTtl?: number },
    ) {
      store.set(key, { value, ttl: options?.expirationTtl });
    },
    async delete(key: string) {
      store.delete(key);
    },
  } as unknown as KVNamespace;
  return { kv, store };
}

const SAMPLE_SM = `#TITLE:Uploader A Secret Title;
#SUBTITLE:Private Subtitle;
#ARTIST:Secret Artist;
#BANNER:secret-banner.png;
#BACKGROUND:secret-bg.png;
#JACKET:secret-jacket.png;
#MUSIC:secret-file.mp3;
#OFFSET:-0.012;
#BPMS:0.000=140.000;
#CREDIT:StepCOVNet;
#NOTES:
     dance-single:
     :
     Hard:
     8:
     0,0,0,0,0:
1000
0100
0010
0001
;
`;

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("Server-side KV chart cache (worker/lib/chartCache.ts)", () => {
  it("strips user-identifying metadata (incl. BOM and escaped semicolons) and safely personalizes titles with $'/$&", () => {
    const smWithBomAndEscaped =
      `\uFEFF#TITLE:Secret\\;Tail Name;\n#ARTIST:Art\\;Hidden;\n` +
      SAMPLE_SM.slice(SAMPLE_SM.indexOf("#SUBTITLE:"));
    const sanitized = sanitizeSmForCache(smWithBomAndEscaped);
    expect(sanitized.startsWith("#TITLE:;")).toBe(true);
    expect(sanitized).toContain("#SUBTITLE:;");
    expect(sanitized).toContain("#ARTIST:;");
    expect(sanitized).toContain("#BANNER:;");
    expect(sanitized).toContain("#BACKGROUND:;");
    expect(sanitized).toContain("#JACKET:;");
    expect(sanitized).toContain("#MUSIC:;");
    expect(sanitized).toContain("#BPMS:0.000=140.000;");
    expect(sanitized).toContain("#OFFSET:-0.012;");
    expect(sanitized).toContain("#CREDIT:StepCOVNet;");
    expect(sanitized).not.toContain("Secret");
    expect(sanitized).not.toContain("Tail Name");
    expect(sanitized).not.toContain("Hidden");
    expect(sanitized).not.toContain("secret-file.mp3");
    // Note data is untouched byte-for-byte
    expect(sanitized.slice(sanitized.indexOf("#NOTES:"))).toBe(
      SAMPLE_SM.slice(SAMPLE_SM.indexOf("#NOTES:")),
    );

    const personalized = personalizeCachedSm(
      sanitized,
      "Rock $' $& $` Roll\\;\r\n#ARTIST:Injected\\",
    );
    expect(personalized).toContain("#TITLE:Rock $' $& $` Roll #ARTIST:Injected;");
    expect(personalized).not.toContain("\\;");
    // $' must NOT duplicate #BPMS inside #TITLE
    expect(personalized.match(/#BPMS:/g)).toHaveLength(1);
    expect(personalized).not.toContain("Uploader A Secret Title");
    expect(personalized.slice(personalized.indexOf("#NOTES:"))).toBe(
      SAMPLE_SM.slice(SAMPLE_SM.indexOf("#NOTES:")),
    );
  });

  it("caches completed charts across Web, Desktop, and Mobile with PII isolation and zero Modal wake on HIT", async () => {
    const { kv: rateKv, store: rateStore } = createMemoryKv();
    const { kv: cacheKv, store: cacheStore } = createMemoryKv();
    const audioBytes = new Uint8Array([0x4f, 0x67, 0x67, 0x53, 10, 20, 30, 40]);

    let modalCreateCalls = 0;
    let modalPollCalls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: string | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("turnstile/v0/siteverify")) {
          const bodyText = String(init?.body ?? "");
          const action = bodyText.includes("desktop-token")
            ? DESKTOP_TURNSTILE_ACTION
            : "generate_chart";
          return new Response(
            JSON.stringify({
              success: true,
              action,
              hostname: "stepcov.net",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (url === "https://modal.example/jobs") {
          modalCreateCalls += 1;
          return new Response(
            JSON.stringify({ job_id: "fc_modal_job_001", status: "queued" }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (url === "https://modal.example/jobs/fc_modal_job_001") {
          modalPollCalls += 1;
          return new Response(
            JSON.stringify({
              status: "completed",
              sm_text: SAMPLE_SM,
              title: "Uploader A Secret Title",
              bpm: 140,
              duration_sec: 123.5,
              preset_version: "2026.12.27-fast-drumsim",
              banner_b64: "c2VjcmV0LWJhbm5lcg==",
              background_b64: "c2VjcmV0LWJn",
              jacket_b64: "c2VjcmV0LWphY2tldA==",
              jacket_filename: "secret.png",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        throw new Error(`Unexpected fetch URL: ${url}`);
      }),
    );

    const webEnv: JobsEnv = {
      UPLOAD_ENABLED: "true",
      RATE_LIMIT_KV: rateKv,
      CHART_CACHE_KV: cacheKv,
      CHART_CACHE_PRESET_VERSION: "2026.12.27-fast-drumsim",
      TURNSTILE_SECRET_KEY: "ts-secret",
      TURNSTILE_HOSTNAMES: "stepcov.net",
      MODAL_INGRESS_URL: "https://modal.example",
      MODAL_API_SECRET: "modal-secret",
    };

    // 1. First upload on Web -> MISS -> populates cache on completed poll
    const firstCreate = await handleJobCreate(
      new Request("https://stepcov.net/api/jobs", {
        method: "POST",
        headers: {
          "CF-Connecting-IP": "198.51.100.1",
          "X-Turnstile-Token": "web-token",
          "X-Song-Title": encodeURIComponent("Uploader A Secret Title"),
          "X-Audio-Filename": "secret-file.ogg",
        },
        body: audioBytes,
      }),
      webEnv,
    );
    expect(firstCreate.status).toBe(200);
    expect(firstCreate.headers.get("X-StepCOVNet-Cache")).toBe("MISS");
    const firstJob = (await firstCreate.json()) as { job_id: string };
    expect(firstJob.job_id).toBe("fc_modal_job_001");
    expect(modalCreateCalls).toBe(1);

    const firstPoll = await handleJobPoll(
      new Request("https://stepcov.net/api/jobs/fc_modal_job_001", {
        headers: { "CF-Connecting-IP": "198.51.100.1" },
      }),
      webEnv,
      firstJob.job_id,
    );
    expect(firstPoll.status).toBe(200);
    expect(firstPoll.headers.get("X-StepCOVNet-Cache")).toBe("MISS");
    expect(modalPollCalls).toBe(1);

    // Verify stored KV record stripped uploader A's PII/title/artwork and deleted pending job meta
    const chartKeys = Array.from(cacheStore.keys()).filter((k) =>
      k.startsWith("chart:v1:"),
    );
    expect(chartKeys).toHaveLength(1);
    expect(cacheStore.has("jmeta:v1:fc_modal_job_001")).toBe(false);
    const storedEntry = cacheStore.get(chartKeys[0])!.value;
    expect(storedEntry).not.toContain("Uploader A Secret Title");
    expect(storedEntry).not.toContain("Secret Artist");
    expect(storedEntry).not.toContain("c2VjcmV0");

    // Record global daily Modal quota count before cache hits
    const globalKey = Array.from(rateStore.keys()).find((k) =>
      k.startsWith("rl:g:d:"),
    )!;
    expect(rateStore.get(globalKey)?.value).toBe("1");

    // 2. Second upload of same audio on Desktop -> HIT (zero Modal calls, zero GPU quota burn!)
    const deskCreate = await handleDesktopJobCreate(
      new Request("https://stepcov.net/api/desktop/jobs", {
        method: "POST",
        headers: {
          "CF-Connecting-IP": "198.51.100.2",
          "X-Turnstile-Token": "desktop-token",
          "X-Song-Title": encodeURIComponent("Desktop User B Mix"),
          "X-Audio-Filename": "my-mix.ogg",
        },
        body: audioBytes,
      }),
      webEnv,
    );
    expect(deskCreate.status).toBe(200);
    expect(deskCreate.headers.get("X-StepCOVNet-Cache")).toBe("HIT");
    const deskCreated = (await deskCreate.json()) as {
      job_id: string;
      cached?: boolean;
    };
    expect(deskCreated.cached).toBe(true);
    expect(isCachedJobId(deskCreated.job_id)).toBe(true);
    expect(modalCreateCalls).toBe(1);
    expect(rateStore.get(globalKey)?.value).toBe("1");

    const deskPoll = await handleDesktopJobPoll(
      new Request(`https://stepcov.net/api/desktop/jobs/${deskCreated.job_id}`, {
        headers: { "CF-Connecting-IP": "198.51.100.2" },
      }),
      webEnv,
      deskCreated.job_id,
    );
    expect(deskPoll.status).toBe(200);
    expect(deskPoll.headers.get("X-StepCOVNet-Cache")).toBe("HIT");
    const deskBody = (await deskPoll.json()) as {
      status: string;
      title: string;
      sm_text: string;
      bpm: number;
      banner_b64: string | null;
      cached: boolean;
    };
    expect(deskBody.status).toBe("completed");
    expect(deskBody.title).toBe("Desktop User B Mix");
    expect(deskBody.sm_text).toContain("#TITLE:Desktop User B Mix;");
    expect(deskBody.sm_text).not.toContain("Uploader A Secret Title");
    expect(deskBody.bpm).toBe(140);
    expect(deskBody.banner_b64).toBeNull();
    expect(deskBody.cached).toBe(true);
    expect(modalPollCalls).toBe(1);

    // 3. Third upload of same audio on Mobile -> HIT (shared cross-platform cache!)
    const mobileEnv: MobileJobsEnv = {
      UPLOAD_ENABLED: "true",
      RATE_LIMIT_KV: rateKv,
      CHART_CACHE_KV: cacheKv,
      CHART_CACHE_PRESET_VERSION: "2026.12.27-fast-drumsim",
      MODAL_INGRESS_URL: "https://modal.example",
      MODAL_API_SECRET: "modal-secret",
      MOBILE_DEV_SECRET: "dev-secret-123",
    };
    const mobCreate = await handleMobileJobCreate(
      new Request("https://stepcov.net/api/mobile/jobs", {
        method: "POST",
        headers: {
          "CF-Connecting-IP": "198.51.100.3",
          "X-Mobile-Dev-Secret": "dev-secret-123",
          "X-Audio-Filename": "Phone%20Track.ogg",
        },
        body: audioBytes,
      }),
      mobileEnv,
      fetch,
    );
    expect(mobCreate.status).toBe(200);
    expect(mobCreate.headers.get("X-StepCOVNet-Cache")).toBe("HIT");
    const mobCreated = (await mobCreate.json()) as { job_id: string };
    expect(isCachedJobId(mobCreated.job_id)).toBe(true);
    // Per-request nonce prevents same-second uploads from sharing token/title keys
    expect(mobCreated.job_id).not.toBe(deskCreated.job_id);
    expect(modalCreateCalls).toBe(1);

    const mobPoll = await handleMobileJobPoll(
      new Request(`https://stepcov.net/api/mobile/jobs/${mobCreated.job_id}`, {
        headers: { "CF-Connecting-IP": "198.51.100.3" },
      }),
      mobileEnv,
      mobCreated.job_id,
      fetch,
    );
    expect(mobPoll.status).toBe(200);
    const mobBody = (await mobPoll.json()) as { title: string; sm_text: string };
    expect(mobBody.title).toBe("Phone Track");
    expect(mobBody.sm_text).toContain("#TITLE:Phone Track;");

    // 4. Bumping CHART_CACHE_PRESET_VERSION auto-invalidates old entries to MISS
    const upgradedEnv: JobsEnv = {
      ...webEnv,
      CHART_CACHE_PRESET_VERSION: "2026.12.30-fast-next",
    };
    const upgradedCreate = await handleJobCreate(
      new Request("https://stepcov.net/api/jobs", {
        method: "POST",
        headers: {
          "CF-Connecting-IP": "198.51.100.4",
          "X-Turnstile-Token": "web-token",
        },
        body: audioBytes,
      }),
      upgradedEnv,
    );
    expect(upgradedCreate.status).toBe(200);
    expect(upgradedCreate.headers.get("X-StepCOVNet-Cache")).toBe("MISS");
    expect(modalCreateCalls).toBe(2);

    // 5. Stateless HMAC-signed token still resolves 200 even if best-effort title KV hasn't replicated across PoPs
    for (const k of Array.from(cacheStore.keys())) {
      if (k.startsWith("cjobt:v1:")) cacheStore.delete(k);
    }
    const crossPopPoll = await resolveCachedJobPoll(webEnv, deskCreated.job_id);
    expect(crossPopPoll).not.toBeNull();
    expect(crossPopPoll?.status).toBe("completed");
    expect(crossPopPoll?.title).toBe("");
    expect(crossPopPoll?.sm_text).toContain("#TITLE:Untitled Song;");

    // 5b. Tampered or expired cache_* token returns 404 without forwarding to Modal
    const tamperedId =
      deskCreated.job_id.slice(0, -1) +
      (deskCreated.job_id.endsWith("A") ? "B" : "A");
    const tamperedPoll = await handleJobPoll(
      new Request(`https://stepcov.net/api/jobs/${tamperedId}`, {
        headers: { "CF-Connecting-IP": "198.51.100.4" },
      }),
      webEnv,
      tamperedId,
    );
    expect(tamperedPoll.status).toBe(404);
    expect(modalPollCalls).toBe(1);

    // 5c. Monotonic preset guard: empty preset_version is a MISS, and an older container
    // finishing mid-rollout cannot downgrade meta:preset_version or overwrite fresh charts
    const fakeHash = "a".repeat(64);
    await cacheKv.put(
      `chart:v1:${fakeHash}`,
      JSON.stringify({
        sm_text: "#TITLE:;\n#BPMS:0=120;\n",
        bpm: 120,
        duration_sec: 60,
        preset_version: "",
        cached_at: Date.now(),
      }),
    );
    expect(await lookupCachedChart(upgradedEnv, fakeHash)).toBeNull();

    await recordPendingJobHash(upgradedEnv, "fc_old_container", fakeHash);
    await cacheCompletedJobResult(
      upgradedEnv,
      "fc_old_container",
      JSON.stringify({
        status: "completed",
        sm_text: SAMPLE_SM,
        bpm: 140,
        duration_sec: 100,
        preset_version: "2026.12.20-fast-old",
      }),
    );
    expect(cacheStore.get("meta:preset_version")?.value).not.toBe(
      "2026.12.20-fast-old",
    );
    expect(await lookupCachedChart(upgradedEnv, fakeHash)).toBeNull();

    // 6. resolveActivePresetVersion picks newer chronological date across config vs observed Modal version
    expect(
      resolveActivePresetVersion(
        "2026.12.27-fast-drumsim",
        "2026.12.29-fast-v2",
      ),
    ).toBe("2026.12.29-fast-v2");
    expect(
      resolveActivePresetVersion(
        "2026.12.30-fast-v3",
        "2026.12.27-fast-drumsim",
      ),
    ).toBe("2026.12.30-fast-v3");
  });

  it("enforces 25 MB limit during cached upload hashing and rejects unauthenticated requests before cache lookup", async () => {
    const { kv: rateKv } = createMemoryKv();
    const { kv: cacheKv } = createMemoryKv();
    const cacheGetSpy = vi.spyOn(cacheKv, "get");

    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            success: true,
            action: "generate_chart",
            hostname: "stepcov.net",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      ),
    );

    const env: JobsEnv = {
      UPLOAD_ENABLED: "true",
      RATE_LIMIT_KV: rateKv,
      CHART_CACHE_KV: cacheKv,
      TURNSTILE_SECRET_KEY: "ts-secret",
      TURNSTILE_HOSTNAMES: "stepcov.net",
      MODAL_INGRESS_URL: "https://modal.example",
      MODAL_API_SECRET: "modal-secret",
    };

    // Unauthenticated (missing Turnstile) must never touch CHART_CACHE_KV
    const unauth = await handleJobCreate(
      new Request("https://stepcov.net/api/jobs", {
        method: "POST",
        body: new Uint8Array([1, 2, 3, 4]),
      }),
      env,
    );
    expect(unauth.status).toBe(403);
    expect(cacheGetSpy).not.toHaveBeenCalled();

    // Chunked > 25 MB payload streams past 12 MB cap without double-buffering and rejects at 413
    const passthroughRes = await readAudioForCacheLookup(
      new ReadableStream<Uint8Array>({
        start(c) {
          c.enqueue(new Uint8Array(1024));
          c.close();
        },
      }),
      MAX_CACHEABLE_AUDIO_BYTES + 1,
    );
    expect(passthroughRes.kind).toBe("stream_passthrough");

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
            { status: 200, headers: { "Content-Type": "application/json" } },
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
    const oversized = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (sent >= 5) {
          controller.close();
          return;
        }
        sent += 1;
        controller.enqueue(chunk);
      },
    });
    const bigRes = await handleJobCreate(
      new Request("https://stepcov.net/api/jobs", {
        method: "POST",
        headers: { "X-Turnstile-Token": "valid-token" },
        body: oversized,
        ...({ duplex: "half" } as Record<string, unknown>),
      }),
      env,
    );
    expect(bigRes.status).toBe(413);
  });
});
