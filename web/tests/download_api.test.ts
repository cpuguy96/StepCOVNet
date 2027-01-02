import { afterEach, describe, expect, it, vi } from "vitest";
import { handleDownload, type DownloadEnv } from "../worker/routes/download";

function callDownload(
  platform: string,
  opts: { method?: string; query?: string; env?: DownloadEnv; headers?: HeadersInit } = {},
) {
  const qs = opts.query ? `?${opts.query}` : "";
  const request = new Request(
    `https://stepcov.net/api/download/${platform}${qs}`,
    { method: opts.method ?? "GET", headers: opts.headers },
  );
  return handleDownload(request, opts.env ?? {}, platform);
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Direct stable-release desktop download endpoint (/api/download/:platform)", () => {
  it("streams the stable Windows .exe installer directly with attachment headers", async () => {
    const exeBytes = new Uint8Array([0x4d, 0x5a, 0x90, 0x00, 1, 2, 3]);
    const fetchMock = vi.fn(async (url: string) => {
      expect(url).toBe(
        "https://github.com/cpuguy96/StepCOVNet/releases/latest/download/StepCOVNet-Setup-windows-x64.exe",
      );
      return new Response(exeBytes, {
        status: 200,
        headers: { "Content-Length": String(exeBytes.byteLength) },
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    const res = await callDownload("windows");
    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Type")).toBe(
      "application/vnd.microsoft.portable-executable",
    );
    expect(res.headers.get("Content-Disposition")).toBe(
      'attachment; filename="StepCOVNet-Setup-windows-x64.exe"',
    );
    expect(res.headers.get("Content-Length")).toBe(String(exeBytes.byteLength));
    expect(res.headers.get("X-Content-Type-Options")).toBe("nosniff");
    expect(res.headers.get("X-StepCOVNet-Channel")).toBe("stable");
    const out = new Uint8Array(await res.arrayBuffer());
    expect(Array.from(out)).toEqual(Array.from(exeBytes));
  });

  it("supports ?format=zip and falls back to portable zip when Windows .exe is not published yet", async () => {
    const zipBytes = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 7, 8]);
    const calls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        calls.push(url);
        if (url.endsWith(".exe")) {
          return new Response("Not Found", { status: 404 });
        }
        return new Response(zipBytes, { status: 200 });
      }),
    );

    const fallbackRes = await callDownload("windows");
    expect(fallbackRes.status).toBe(200);
    expect(fallbackRes.headers.get("Content-Type")).toBe("application/zip");
    expect(fallbackRes.headers.get("Content-Disposition")).toBe(
      'attachment; filename="StepCOVNet-Portable-windows-x64.zip"',
    );
    expect(calls).toEqual([
      "https://github.com/cpuguy96/StepCOVNet/releases/latest/download/StepCOVNet-Setup-windows-x64.exe",
      "https://github.com/cpuguy96/StepCOVNet/releases/download/nightly/StepCOVNet-Setup-nightly-windows-x64.exe",
      "https://github.com/cpuguy96/StepCOVNet/releases/latest/download/StepCOVNet-Portable-windows-x64.zip",
    ]);

    calls.length = 0;
    const explicitZip = await callDownload("windows", { query: "format=zip" });
    expect(explicitZip.status).toBe(200);
    expect(calls).toEqual([
      "https://github.com/cpuguy96/StepCOVNet/releases/latest/download/StepCOVNet-Portable-windows-x64.zip",
    ]);
  });

  it("falls back seamlessly to the nightly release when stable is not published yet", async () => {
    const dmgBytes = new Uint8Array([0x00, 0x01, 0x02, 0x03, 9, 9]);
    const calls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        calls.push(url);
        if (url.includes("/releases/latest/download/")) {
          return new Response("Not Found", { status: 404 });
        }
        return new Response(dmgBytes, { status: 200 });
      }),
    );

    const res = await callDownload("macos");
    expect(res.status).toBe(200);
    expect(calls).toEqual([
      "https://github.com/cpuguy96/StepCOVNet/releases/latest/download/StepCOVNet-macos-arm64.dmg",
      "https://github.com/cpuguy96/StepCOVNet/releases/download/nightly/StepCOVNet-nightly-macos-arm64.dmg",
    ]);
    expect(res.headers.get("Content-Type")).toBe("application/x-apple-diskimage");
    expect(res.headers.get("Content-Disposition")).toBe(
      'attachment; filename="StepCOVNet-nightly-macos-arm64.dmg"',
    );
    expect(res.headers.get("X-StepCOVNet-Channel")).toBe("nightly");
  });

  it("supports HEAD requests, rejects unknown platforms with 404, and rejects unsupported methods with 405", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: RequestInit) => {
        expect(init?.method).toBe("HEAD");
        return new Response(null, {
          status: 200,
          headers: { "Content-Length": "26214400" },
        });
      }),
    );

    const headRes = await callDownload("linux", { method: "HEAD" });
    expect(headRes.status).toBe(200);
    expect(headRes.headers.get("Content-Length")).toBe("26214400");
    expect(headRes.headers.get("Content-Type")).toBe("application/x-executable");
    expect(headRes.headers.get("Content-Disposition")).toBe(
      'attachment; filename="StepCOVNet-x86_64.AppImage"',
    );

    const badPlat = await callDownload("solaris");
    expect(badPlat.status).toBe(404);

    // Ensure Object.prototype keys never bypass static platform allowlist
    expect((await callDownload("constructor")).status).toBe(404);
    expect((await callDownload("__proto__")).status).toBe(404);

    // Reject path-traversal repo configs cleanly
    expect(
      (
        await callDownload("windows", {
          env: { GITHUB_RELEASE_REPO: "../evil" },
        })
      ).status,
    ).toBe(500);

    const badMethod = await callDownload("windows", { method: "POST" });
    expect(badMethod.status).toBe(405);
    expect(badMethod.headers.get("Allow")).toBe("GET, HEAD");
  });

  it("returns 503 with Retry-After when neither stable nor nightly release exists yet", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("Not Found", { status: 404 })),
    );

    const res = await callDownload("windows");
    expect(res.status).toBe(503);
    expect(res.headers.get("Retry-After")).toBe("120");
    expect(res.headers.get("Content-Type")).toContain("application/json");

    // Browser navigation receives a readable HTML status page instead of raw JSON
    const htmlRes = await callDownload("windows", {
      headers: { Accept: "text/html,application/xhtml+xml" },
    });
    expect(htmlRes.status).toBe(503);
    expect(htmlRes.headers.get("Content-Type")).toContain("text/html");
    const html = await htmlRes.text();
    expect(html).toContain('href="/download/"');
    expect(html).toContain("a:focus-visible{");
  });

  it("handles ?channel=nightly, upstream 502 errors, and network failure fallback", async () => {
    const calls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        calls.push(url);
        if (calls.length === 1) {
          throw new Error("network timeout");
        }
        return new Response(new Uint8Array([0x7f, 0x45, 0x4c, 0x46]), {
          status: 200,
        });
      }),
    );

    const res = await callDownload("linux", { query: "channel=NIGHTLY&format=ZIP" });
    expect(res.status).toBe(200);
    expect(calls).toEqual([
      "https://github.com/cpuguy96/StepCOVNet/releases/download/nightly/StepCOVNet-Portable-nightly-linux-x64.zip",
      "https://github.com/cpuguy96/StepCOVNet/releases/latest/download/StepCOVNet-Portable-linux-x64.zip",
    ]);
    expect(res.headers.get("X-StepCOVNet-Channel")).toBe("stable");

    calls.length = 0;
    const nightlyPrimary = await callDownload("windows", { query: "channel=nightly" });
    expect(nightlyPrimary.status).toBe(200);
    expect(calls).toEqual([
      "https://github.com/cpuguy96/StepCOVNet/releases/download/nightly/StepCOVNet-Setup-nightly-windows-x64.exe",
      "https://github.com/cpuguy96/StepCOVNet/releases/latest/download/StepCOVNet-Setup-windows-x64.exe",
    ]);
    expect(nightlyPrimary.headers.get("Content-Type")).toBe(
      "application/vnd.microsoft.portable-executable",
    );

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("Bad Gateway", { status: 500 })),
    );
    const errRes = await callDownload("windows");
    expect(errRes.status).toBe(502);
  });

  it("redirects Windows default downloads to Microsoft Store Web Installer when MS_STORE_PRODUCT_ID is set", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith(".msix")) {
        return new Response(new Uint8Array([0x50, 0x4b, 0x03, 0x04]), {
          status: 200,
        });
      }
      return new Response(new Uint8Array([0x4d, 0x5a, 0x90, 0x00]), {
        status: 200,
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    const storeEnv: DownloadEnv = { MS_STORE_PRODUCT_ID: "9PM43QZT7GFH" };
    const storeRes = await callDownload("windows", { env: storeEnv });
    expect(storeRes.status).toBe(302);
    expect(storeRes.headers.get("Location")).toBe(
      "https://get.microsoft.com/installer/download/9PM43QZT7GFH?referrer=appbadge&launch=true&mode=mini",
    );
    expect(storeRes.headers.get("X-StepCOVNet-Distribution")).toBe(
      "microsoft-store",
    );
    expect(fetchMock).not.toHaveBeenCalled();

    const headStoreRes = await callDownload("windows", {
      method: "HEAD",
      env: storeEnv,
    });
    expect(headStoreRes.status).toBe(302);
    expect(headStoreRes.body).toBeNull();
    expect(headStoreRes.headers.get("Location")).toBe(
      "https://get.microsoft.com/installer/download/9PM43QZT7GFH?referrer=appbadge&launch=true&mode=mini",
    );
    expect(fetchMock).not.toHaveBeenCalled();

    // Explicit format=exe, format=msix, and channel=nightly bypass the Store redirect.
    const exeRes = await callDownload("windows", {
      env: storeEnv,
      query: "format=exe",
    });
    expect(exeRes.status).toBe(200);
    expect(exeRes.headers.get("Content-Disposition")).toBe(
      'attachment; filename="StepCOVNet-Setup-windows-x64.exe"',
    );

    const msixRes = await callDownload("windows", {
      env: storeEnv,
      query: "format=msix",
    });
    expect(msixRes.status).toBe(200);
    expect(msixRes.headers.get("Content-Type")).toBe("application/msix");
    expect(msixRes.headers.get("Content-Disposition")).toBe(
      'attachment; filename="StepCOVNet-windows-x64.msix"',
    );

    const nightlyRes = await callDownload("windows", {
      env: storeEnv,
      query: "channel=nightly",
    });
    expect(nightlyRes.status).toBe(200);
    expect(nightlyRes.headers.get("Content-Disposition")).toBe(
      'attachment; filename="StepCOVNet-Setup-nightly-windows-x64.exe"',
    );

    const badStore = await callDownload("windows", {
      env: { MS_STORE_PRODUCT_ID: "../evil" },
    });
    expect(badStore.status).toBe(500);
  });

  it("falls back to legacy Linux AppImage filename until new x86_64 release is published", async () => {
    const calls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        calls.push(url);
        if (url.endsWith("-x86_64.AppImage")) {
          return new Response("Not Found", { status: 404 });
        }
        return new Response(new Uint8Array([0x7f, 0x45, 0x4c, 0x46]), {
          status: 200,
        });
      }),
    );

    const res = await callDownload("linux");
    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Disposition")).toBe(
      'attachment; filename="StepCOVNet-linux-x64.AppImage"',
    );
    expect(calls).toEqual([
      "https://github.com/cpuguy96/StepCOVNet/releases/latest/download/StepCOVNet-x86_64.AppImage",
      "https://github.com/cpuguy96/StepCOVNet/releases/latest/download/StepCOVNet-linux-x64.AppImage",
    ]);
  });

  it("caches resolved GitHub release candidate metadata in caches.default for HEAD hits and fast direct GET streaming", async () => {
    const cacheMap = new Map<string, string>();
    const fakeEdgeCache = {
      async match(req: Request) {
        const stored = cacheMap.get(req.url);
        return stored
          ? new Response(stored, {
              status: 200,
              headers: { "Content-Type": "application/json" },
            })
          : undefined;
      },
      async put(req: Request, res: Response) {
        cacheMap.set(req.url, await res.text());
      },
      async delete(req: Request) {
        return cacheMap.delete(req.url);
      },
    };
    vi.stubGlobal("caches", { default: fakeEdgeCache });

    const dmgBytes = new Uint8Array([0x01, 0x02, 0x03, 0x04]);
    const calls: string[] = [];
    let failNightlyOnce = false;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        calls.push(url);
        if (url.includes("/releases/latest/download/")) {
          return new Response("Not Found", { status: 404 });
        }
        if (failNightlyOnce) {
          failNightlyOnce = false;
          return new Response("Not Found", { status: 404 });
        }
        return new Response(dmgBytes, {
          status: 200,
          headers: { "Content-Length": String(dmgBytes.byteLength) },
        });
      }),
    );

    // 1. First GET misses edge cache, probes stable (404) -> nightly (200), caches resolved metadata
    const missRes = await callDownload("macos");
    expect(missRes.status).toBe(200);
    expect(missRes.headers.get("X-StepCOVNet-Cache")).toBe("MISS");
    expect(calls).toHaveLength(2);

    // 2. Subsequent HEAD (including arbitrary bogus query params) hits normalized edge cache with ZERO GitHub fetches
    calls.length = 0;
    const headHit = await callDownload("macos", {
      method: "HEAD",
      query: "channel=arbitrary&format=bogus",
    });
    expect(headHit.status).toBe(200);
    expect(headHit.body).toBeNull();
    expect(headHit.headers.get("X-StepCOVNet-Cache")).toBe("HIT");
    expect(headHit.headers.get("Content-Length")).toBe("4");
    expect(headHit.headers.get("Content-Disposition")).toBe(
      'attachment; filename="StepCOVNet-nightly-macos-arm64.dmg"',
    );
    expect(calls).toHaveLength(0);

    // 3. Subsequent GET hits edge cache and streams directly from nightly URL (1 fetch, skipping 404 probe!)
    const getHit = await callDownload("macos");
    expect(getHit.status).toBe(200);
    expect(getHit.headers.get("X-StepCOVNet-Cache")).toBe("HIT");
    expect(calls).toEqual([
      "https://github.com/cpuguy96/StepCOVNet/releases/download/nightly/StepCOVNet-nightly-macos-arm64.dmg",
    ]);
    expect(new Uint8Array(await getHit.arrayBuffer())).toEqual(dmgBytes);

    // 4. If cached URL suddenly returns 404, evicts stale entry and recovers via full candidate loop
    calls.length = 0;
    failNightlyOnce = true;
    const recovered = await callDownload("macos");
    expect(recovered.status).toBe(200);
    expect(recovered.headers.get("X-StepCOVNet-Cache")).toBe("MISS");
    expect(calls.length).toBeGreaterThanOrEqual(3);
  });

  it("cancels unconsumed upstream response bodies on HEAD requests", async () => {
    const cancelSpy = vi.fn().mockResolvedValue(undefined);
    const fakeStream = { cancel: cancelSpy } as unknown as ReadableStream;
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: true,
        status: 200,
        headers: new Headers({ "Content-Length": "1234" }),
        body: fakeStream,
      })),
    );

    const res = await callDownload("linux", { method: "HEAD" });
    expect(res.status).toBe(200);
    expect(res.body).toBeNull();
    expect(cancelSpy).toHaveBeenCalledTimes(1);
  });

  it("evicts and ignores untrusted or stale cached download metadata not in current candidates", async () => {
    const cacheMap = new Map<string, string>();
    const deleteSpy = vi.fn(async (req: Request) => cacheMap.delete(req.url));
    const fakeEdgeCache = {
      async match(req: Request) {
        const stored = cacheMap.get(req.url);
        return stored
          ? new Response(stored, {
              status: 200,
              headers: { "Content-Type": "application/json" },
            })
          : undefined;
      },
      async put(req: Request, res: Response) {
        cacheMap.set(req.url, await res.text());
      },
      delete: deleteSpy,
    };
    vi.stubGlobal("caches", { default: fakeEdgeCache });

    const cacheKey =
      "https://stepcov.net/__cache/download/v1/cpuguy96%2FStepCOVNet/macos/default/default";
    const fetchedUrls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        fetchedUrls.push(url);
        return new Response(new Uint8Array([0x01, 0x02]), {
          status: 200,
          headers: { "Content-Length": "2" },
        });
      }),
    );

    for (const badPayload of [
      JSON.stringify({
        url: "https://evil.example/payload.dmg",
        filename: 'evil.dmg"\r\nX-Injected: 1',
        channel: "stable",
        contentType: "application/x-apple-diskimage",
      }),
      JSON.stringify({
        url: "https://github.com/cpuguy96/StepCOVNet/releases/latest/download/StepCOVNet-macos-arm64.dmg",
        filename: "StepCOVNet-macos-arm64.dmg",
        channel: "nightly",
        contentType: "application/x-apple-diskimage",
      }),
      "null",
      "{not-json",
    ]) {
      fetchedUrls.length = 0;
      deleteSpy.mockClear();
      cacheMap.set(cacheKey, badPayload);

      const res = await callDownload("macos");
      expect(res.status).toBe(200);
      expect(res.headers.get("X-StepCOVNet-Cache")).toBe("MISS");
      expect(res.headers.get("Content-Disposition")).toBe(
        'attachment; filename="StepCOVNet-macos-arm64.dmg"',
      );
      expect(deleteSpy).toHaveBeenCalledTimes(1);
      expect(fetchedUrls).toEqual([
        "https://github.com/cpuguy96/StepCOVNet/releases/latest/download/StepCOVNet-macos-arm64.dmg",
      ]);
    }
  });
});
