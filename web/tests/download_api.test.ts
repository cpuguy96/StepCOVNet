import { afterEach, describe, expect, it, vi } from "vitest";
import {
  onRequest,
  onRequestGet,
  onRequestHead,
  type DownloadEnv,
} from "../functions/api/download/[platform]";

function makeCtx(
  platform: string,
  opts: { method?: string; query?: string; env?: DownloadEnv } = {},
) {
  const qs = opts.query ? `?${opts.query}` : "";
  return {
    request: new Request(
      `https://stepcov.net/api/download/${platform}${qs}`,
      { method: opts.method ?? "GET" },
    ),
    env: opts.env ?? {},
    params: { platform },
  } as unknown as Parameters<typeof onRequestGet>[0];
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Direct latest-release desktop download endpoint (/api/download/[platform])", () => {
  it("streams the latest stable Windows .exe installer directly with attachment headers", async () => {
    const exeBytes = new Uint8Array([0x4d, 0x5a, 0x90, 0x00, 1, 2, 3]);
    const fetchMock = vi.fn(async (url: string) => {
      expect(url).toBe(
        "https://github.com/cpuguy96/StepCOVNet/releases/download/latest/StepCOVNet-Setup-windows-x64.exe",
      );
      return new Response(exeBytes, {
        status: 200,
        headers: { "Content-Length": String(exeBytes.byteLength) },
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    const res = await onRequestGet(makeCtx("windows"));
    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Type")).toBe(
      "application/vnd.microsoft.portable-executable",
    );
    expect(res.headers.get("Content-Disposition")).toBe(
      'attachment; filename="StepCOVNet-Setup-windows-x64.exe"',
    );
    expect(res.headers.get("Content-Length")).toBe(String(exeBytes.byteLength));
    expect(res.headers.get("X-Content-Type-Options")).toBe("nosniff");
    expect(res.headers.get("X-StepCOVNet-Channel")).toBe("latest");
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

    const fallbackRes = await onRequestGet(makeCtx("windows"));
    expect(fallbackRes.status).toBe(200);
    expect(fallbackRes.headers.get("Content-Type")).toBe("application/zip");
    expect(fallbackRes.headers.get("Content-Disposition")).toBe(
      'attachment; filename="StepCOVNet-Portable-windows-x64.zip"',
    );
    expect(calls).toEqual([
      "https://github.com/cpuguy96/StepCOVNet/releases/download/latest/StepCOVNet-Setup-windows-x64.exe",
      "https://github.com/cpuguy96/StepCOVNet/releases/download/nightly/StepCOVNet-Setup-nightly-windows-x64.exe",
      "https://github.com/cpuguy96/StepCOVNet/releases/download/latest/StepCOVNet-Portable-windows-x64.zip",
    ]);

    calls.length = 0;
    const explicitZip = await onRequestGet(
      makeCtx("windows", { query: "format=zip" }),
    );
    expect(explicitZip.status).toBe(200);
    expect(calls).toEqual([
      "https://github.com/cpuguy96/StepCOVNet/releases/download/latest/StepCOVNet-Portable-windows-x64.zip",
    ]);
  });

  it("falls back seamlessly to the nightly release when stable latest is not published yet", async () => {
    const dmgBytes = new Uint8Array([0x00, 0x01, 0x02, 0x03, 9, 9]);
    const calls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        calls.push(url);
        if (url.includes("/releases/download/latest/")) {
          return new Response("Not Found", { status: 404 });
        }
        return new Response(dmgBytes, { status: 200 });
      }),
    );

    const res = await onRequestGet(makeCtx("macos"));
    expect(res.status).toBe(200);
    expect(calls).toEqual([
      "https://github.com/cpuguy96/StepCOVNet/releases/download/latest/StepCOVNet-macos-arm64.dmg",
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

    const headRes = await onRequestHead(makeCtx("linux", { method: "HEAD" }));
    expect(headRes.status).toBe(200);
    expect(headRes.headers.get("Content-Length")).toBe("26214400");
    expect(headRes.headers.get("Content-Type")).toBe("application/x-executable");
    expect(headRes.headers.get("Content-Disposition")).toBe(
      'attachment; filename="StepCOVNet-linux-x64.AppImage"',
    );

    const badPlat = await onRequestGet(makeCtx("solaris"));
    expect(badPlat.status).toBe(404);

    // Ensure Object.prototype keys never bypass static platform allowlist
    expect((await onRequestGet(makeCtx("constructor"))).status).toBe(404);
    expect((await onRequestGet(makeCtx("__proto__"))).status).toBe(404);

    // Reject path-traversal repo configs cleanly
    expect(
      (
        await onRequestGet(
          makeCtx("windows", { env: { GITHUB_RELEASE_REPO: "../evil" } }),
        )
      ).status,
    ).toBe(500);

    const badMethod = await onRequest(makeCtx("windows", { method: "POST" }));
    expect(badMethod.status).toBe(405);
    expect(badMethod.headers.get("Allow")).toBe("GET, HEAD");
  });

  it("returns 503 with Retry-After when neither latest nor nightly release exists yet", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("Not Found", { status: 404 })),
    );

    const res = await onRequestGet(makeCtx("windows"));
    expect(res.status).toBe(503);
    expect(res.headers.get("Retry-After")).toBe("120");
    expect(res.headers.get("Content-Type")).toContain("application/json");

    // Browser navigation receives a readable HTML status page instead of raw JSON
    const htmlCtx = {
      request: new Request("https://stepcov.net/api/download/windows", {
        method: "GET",
        headers: { Accept: "text/html,application/xhtml+xml" },
      }),
      env: {},
      params: { platform: "windows" },
    } as unknown as Parameters<typeof onRequestGet>[0];
    const htmlRes = await onRequestGet(htmlCtx);
    expect(htmlRes.status).toBe(503);
    expect(htmlRes.headers.get("Content-Type")).toContain("text/html");
    const html = await htmlRes.text();
    expect(html).toContain('href="/download"');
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

    const res = await onRequestGet(
      makeCtx("linux", { query: "channel=NIGHTLY&format=ZIP" }),
    );
    expect(res.status).toBe(200);
    expect(calls).toEqual([
      "https://github.com/cpuguy96/StepCOVNet/releases/download/nightly/StepCOVNet-Portable-nightly-linux-x64.zip",
      "https://github.com/cpuguy96/StepCOVNet/releases/download/latest/StepCOVNet-Portable-linux-x64.zip",
    ]);
    expect(res.headers.get("X-StepCOVNet-Channel")).toBe("latest");

    calls.length = 0;
    const nightlyPrimary = await onRequestGet(
      makeCtx("windows", { query: "channel=nightly" }),
    );
    expect(nightlyPrimary.status).toBe(200);
    expect(calls).toEqual([
      "https://github.com/cpuguy96/StepCOVNet/releases/download/nightly/StepCOVNet-Setup-nightly-windows-x64.exe",
      "https://github.com/cpuguy96/StepCOVNet/releases/download/latest/StepCOVNet-Setup-windows-x64.exe",
    ]);
    expect(nightlyPrimary.headers.get("Content-Type")).toBe(
      "application/vnd.microsoft.portable-executable",
    );

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("Bad Gateway", { status: 500 })),
    );
    const errRes = await onRequestGet(makeCtx("windows"));
    expect(errRes.status).toBe(502);
  });
});
