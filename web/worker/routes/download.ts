import { runBackgroundOrAwait } from "../lib/chartCache";

export interface DownloadEnv {
  GITHUB_RELEASE_REPO?: string;
  MS_STORE_PRODUCT_ID?: string;
}

const DEFAULT_REPO = "cpuguy96/StepCOVNet";
const UPSTREAM_TIMEOUT_MS = 25_000;
const DOWNLOAD_CACHE_TTL_SEC = 300;
const MIME_EXE = "application/vnd.microsoft.portable-executable";
const MIME_MSIX = "application/msix";
const MIME_DMG = "application/x-apple-diskimage";
const MIME_APPIMAGE = "application/x-executable";
const MIME_ZIP = "application/zip";
const SAFE_STORE_PRODUCT_ID_RE = /^[A-Za-z0-9]{12}$/;

interface CachedDownloadMeta {
  url: string;
  filename: string;
  channel: "stable" | "nightly";
  contentType: string;
  contentLength?: string;
}

function getDefaultEdgeCache(): Cache | null {
  if (typeof caches === "undefined" || !caches) return null;
  const candidate = (caches as unknown as { default?: Cache }).default;
  return candidate && typeof candidate.match === "function" ? candidate : null;
}

function normalizeCacheChannel(channelParam: string | null): string {
  return channelParam === "nightly" ? "nightly" : "default";
}

function normalizeCacheFormat(formatParam: string | null): string {
  if (formatParam === "zip" || formatParam === "msix" || formatParam === "exe") {
    return formatParam;
  }
  return "default";
}

function buildDownloadCacheRequest(
  repo: string,
  platform: string,
  channelParam: string | null,
  formatParam: string | null,
): Request {
  const normChannel = normalizeCacheChannel(channelParam);
  const normFormat = normalizeCacheFormat(formatParam);
  const key = `https://stepcov.net/__cache/download/v1/${encodeURIComponent(repo)}/${encodeURIComponent(platform)}/${normChannel}/${normFormat}`;
  return new Request(key, { method: "GET" });
}

function buildDownloadResponseHeaders(
  meta: {
    contentType: string;
    filename: string;
    channel: "stable" | "nightly";
    contentLength?: string | null;
  },
  cacheState?: "HIT" | "MISS",
): Headers {
  const headers = new Headers();
  headers.set("Content-Type", meta.contentType);
  headers.set(
    "Content-Disposition",
    `attachment; filename="${meta.filename}"`,
  );
  headers.set("Cache-Control", `public, max-age=${DOWNLOAD_CACHE_TTL_SEC}`);
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("X-StepCOVNet-Channel", meta.channel);
  if (cacheState) {
    headers.set("X-StepCOVNet-Cache", cacheState);
  }
  if (meta.contentLength && /^\d+$/.test(meta.contentLength)) {
    headers.set("Content-Length", meta.contentLength);
  }
  return headers;
}

interface AssetVariant {
  readonly stableAsset: string;
  readonly nightlyAsset: string;
  readonly contentType: string;
}

interface PlatformSpec {
  readonly bundleId: string;
  readonly primary: AssetVariant;
  readonly legacyPrimary?: AssetVariant;
  readonly msix?: AssetVariant;
  readonly portableZip?: AssetVariant;
}

const PLATFORMS = new Map<string, PlatformSpec>([
  [
    "windows",
    {
      bundleId: "windows-x64",
      primary: {
        stableAsset: "StepCOVNet-Setup-windows-x64.exe",
        nightlyAsset: "StepCOVNet-Setup-nightly-windows-x64.exe",
        contentType: MIME_EXE,
      },
      msix: {
        stableAsset: "StepCOVNet-windows-x64.msix",
        nightlyAsset: "StepCOVNet-nightly-windows-x64.msix",
        contentType: MIME_MSIX,
      },
      portableZip: {
        stableAsset: "StepCOVNet-Portable-windows-x64.zip",
        nightlyAsset: "StepCOVNet-Portable-nightly-windows-x64.zip",
        contentType: MIME_ZIP,
      },
    },
  ],
  [
    "macos",
    {
      bundleId: "macos-arm64",
      primary: {
        stableAsset: "StepCOVNet-macos-arm64.dmg",
        nightlyAsset: "StepCOVNet-nightly-macos-arm64.dmg",
        contentType: MIME_DMG,
      },
      portableZip: {
        stableAsset: "StepCOVNet-Portable-macos-arm64.zip",
        nightlyAsset: "StepCOVNet-Portable-nightly-macos-arm64.zip",
        contentType: MIME_ZIP,
      },
    },
  ],
  [
    "linux",
    {
      bundleId: "linux-x64",
      primary: {
        stableAsset: "StepCOVNet-x86_64.AppImage",
        nightlyAsset: "StepCOVNet-nightly-x86_64.AppImage",
        contentType: MIME_APPIMAGE,
      },
      legacyPrimary: {
        stableAsset: "StepCOVNet-linux-x64.AppImage",
        nightlyAsset: "StepCOVNet-nightly-linux-x64.AppImage",
        contentType: MIME_APPIMAGE,
      },
      portableZip: {
        stableAsset: "StepCOVNet-Portable-linux-x64.zip",
        nightlyAsset: "StepCOVNet-Portable-nightly-linux-x64.zip",
        contentType: MIME_ZIP,
      },
    },
  ],
]);

const SAFE_REPO_RE =
  /^[a-zA-Z0-9][a-zA-Z0-9-]{0,38}\/(?!\.{1,2}$)[\w.-]{1,100}$/;

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function errorResponse(
  request: Request,
  error: string,
  status: number,
  extraHeaders?: Record<string, string>,
): Response {
  const accept = request.headers.get("Accept") || "";
  if (request.method === "GET" && accept.includes("text/html")) {
    const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Download Status | StepCOVNet</title>
  <style>
    body{margin:0;min-height:100vh;display:grid;place-items:center;background:#06080c;color:#f8fafc;font-family:system-ui,-apple-system,sans-serif;padding:24px}
    main{max-width:460px;background:#0e131e;border:1px solid rgba(255,255,255,.12);border-radius:16px;padding:28px;text-align:center}
    h1{margin:0 0 10px;font-size:20px}
    p{margin:0 0 20px;color:#cbd5e1;font-size:14px;line-height:1.6}
    a{display:inline-block;padding:10px 18px;border-radius:10px;background:#1d4ed8;color:#fff;text-decoration:none;font-weight:600;font-size:14px}
    a:hover{background:#2563eb}
    a:focus-visible{outline:2px solid rgba(56,189,248,.8);outline-offset:2px}
  </style>
</head>
<body>
  <main>
    <h1>Desktop download unavailable right now</h1>
    <p>${escapeHtml(error)}</p>
    <a href="/download/">Back to Download</a>
  </main>
</body>
</html>`;
    return new Response(html, {
      status,
      headers: {
        "Content-Type": "text/html; charset=utf-8",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        ...extraHeaders,
      },
    });
  }
  return new Response(JSON.stringify({ error }), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      ...extraHeaders,
    },
  });
}

interface DownloadCandidate {
  url: string;
  filename: string;
  channel: "stable" | "nightly";
  contentType: string;
}

function buildVariantCandidates(
  repo: string,
  variant: AssetVariant,
  channelParam: string | null,
): DownloadCandidate[] {
  const releasesBase = `https://github.com/${repo}/releases`;
  const stable: DownloadCandidate = {
    url: `${releasesBase}/latest/download/${variant.stableAsset}`,
    filename: variant.stableAsset,
    channel: "stable",
    contentType: variant.contentType,
  };
  const nightly: DownloadCandidate = {
    url: `${releasesBase}/download/nightly/${variant.nightlyAsset}`,
    filename: variant.nightlyAsset,
    channel: "nightly",
    contentType: variant.contentType,
  };
  return channelParam === "nightly" ? [nightly, stable] : [stable, nightly];
}

function buildStoreWebInstallerUrl(productId: string): string {
  return `https://get.microsoft.com/installer/download/${productId}?referrer=appbadge&launch=true&mode=mini`;
}

function buildCandidates(
  repo: string,
  spec: PlatformSpec,
  channelParam: string | null,
  formatParam: string | null,
): DownloadCandidate[] {
  if (formatParam === "zip" && spec.portableZip) {
    return buildVariantCandidates(repo, spec.portableZip, channelParam);
  }
  if (formatParam === "msix" && spec.msix) {
    return buildVariantCandidates(repo, spec.msix, channelParam);
  }
  const primary = buildVariantCandidates(repo, spec.primary, channelParam);
  if (formatParam === "exe") {
    return primary;
  }
  // Keep requested channel preferred over fallback channel when checking legacy filenames.
  const orderedPrimary: DownloadCandidate[] = spec.legacyPrimary
    ? (() => {
        const legacy = buildVariantCandidates(
          repo,
          spec.legacyPrimary,
          channelParam,
        );
        return [primary[0], legacy[0], primary[1], legacy[1]];
      })()
    : primary;
  if (spec.portableZip) {
    return [
      ...orderedPrimary,
      ...buildVariantCandidates(repo, spec.portableZip, channelParam),
    ];
  }
  return orderedPrimary;
}

export async function handleDownload(
  request: Request,
  env: DownloadEnv,
  platform: string,
  ctx?: ExecutionContext,
): Promise<Response> {
  if (request.method !== "GET" && request.method !== "HEAD") {
    return errorResponse(request, "Method not allowed.", 405, {
      Allow: "GET, HEAD",
    });
  }

  const rawPlatform = platform.trim().toLowerCase();
  const spec = PLATFORMS.get(rawPlatform);
  if (!spec) {
    return errorResponse(
      request,
      "Unknown platform. Supported downloads: windows, macos, linux.",
      404,
    );
  }

  const repo = (env.GITHUB_RELEASE_REPO || DEFAULT_REPO).trim();
  if (!SAFE_REPO_RE.test(repo)) {
    return errorResponse(request, "Release repository is misconfigured.", 500);
  }

  const reqUrl = new URL(request.url);
  const channelParam =
    reqUrl.searchParams.get("channel")?.trim().toLowerCase() ?? null;
  const formatParam =
    reqUrl.searchParams.get("format")?.trim().toLowerCase() ?? null;

  const rawStoreId = (env.MS_STORE_PRODUCT_ID || "").trim();
  if (rawPlatform === "windows" && rawStoreId) {
    if (!SAFE_STORE_PRODUCT_ID_RE.test(rawStoreId)) {
      return errorResponse(
        request,
        "Microsoft Store product ID is misconfigured.",
        500,
      );
    }
    const wantsDirectAsset =
      formatParam === "exe" ||
      formatParam === "msix" ||
      formatParam === "zip" ||
      channelParam === "nightly";
    if (!wantsDirectAsset) {
      return new Response(null, {
        status: 302,
        headers: {
          Location: buildStoreWebInstallerUrl(rawStoreId),
          "Cache-Control": "no-store",
          "X-Content-Type-Options": "nosniff",
          "X-StepCOVNet-Distribution": "microsoft-store",
        },
      });
    }
  }

  const candidates = buildCandidates(repo, spec, channelParam, formatParam);
  const method = request.method === "HEAD" ? "HEAD" : "GET";
  const edgeCache = getDefaultEdgeCache();
  const cacheReq = edgeCache
    ? buildDownloadCacheRequest(repo, rawPlatform, channelParam, formatParam)
    : null;

  if (edgeCache && cacheReq) {
    try {
      const cachedRes = await edgeCache.match(cacheReq);
      if (cachedRes) {
        let cached: Partial<CachedDownloadMeta> | null = null;
        try {
          cached = (await cachedRes.json()) as Partial<CachedDownloadMeta> | null;
        } catch {
          cached = null;
        }
        const matchedCandidate =
          cached &&
          typeof cached === "object" &&
          typeof cached.url === "string" &&
          typeof cached.filename === "string" &&
          (cached.channel === "stable" || cached.channel === "nightly") &&
          typeof cached.contentType === "string"
            ? candidates.find(
                (c) =>
                  c.url === cached.url &&
                  c.filename === cached.filename &&
                  c.channel === cached.channel &&
                  c.contentType === cached.contentType,
              )
            : undefined;
        if (matchedCandidate) {
          const cachedLength =
            typeof cached?.contentLength === "string" &&
            /^\d+$/.test(cached.contentLength)
              ? cached.contentLength
              : undefined;
          if (method === "HEAD") {
            return new Response(null, {
              status: 200,
              headers: buildDownloadResponseHeaders(
                {
                  contentType: matchedCandidate.contentType,
                  filename: matchedCandidate.filename,
                  channel: matchedCandidate.channel,
                  contentLength: cachedLength,
                },
                "HIT",
              ),
            });
          }

          const controller = new AbortController();
          const timer = setTimeout(() => controller.abort(), UPSTREAM_TIMEOUT_MS);
          try {
            const directUpstream = await fetch(matchedCandidate.url, {
              method: "GET",
              redirect: "follow",
              headers: {
                "User-Agent": "StepCOVNet-Web/1.0 (+https://stepcov.net)",
                Accept:
                  "application/octet-stream, application/vnd.microsoft.portable-executable, application/zip, */*",
              },
              signal: controller.signal,
            });
            if (directUpstream.ok) {
              return new Response(directUpstream.body, {
                status: 200,
                headers: buildDownloadResponseHeaders(
                  {
                    contentType: matchedCandidate.contentType,
                    filename: matchedCandidate.filename,
                    channel: matchedCandidate.channel,
                    contentLength:
                      directUpstream.headers.get("Content-Length") ??
                      cachedLength,
                  },
                  "HIT",
                ),
              });
            }
            try {
              await directUpstream.body?.cancel();
            } catch {
              // Ignore stream cancellation error
            }
          } catch {
            // Fall through to full candidate resolution if cached URL failed
          } finally {
            clearTimeout(timer);
          }

          await runBackgroundOrAwait(
            ctx,
            edgeCache.delete(cacheReq),
            "download_edge_cache_delete_error",
          );
        } else {
          await runBackgroundOrAwait(
            ctx,
            edgeCache.delete(cacheReq),
            "download_edge_cache_delete_error",
          );
        }
      }
    } catch {
      // Ignore edge cache read failures and proceed to upstream resolution
    }
  }

  for (const candidate of candidates) {
    // Bound upstream connect/header wait without aborting slow active body streaming
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), UPSTREAM_TIMEOUT_MS);
    let upstream: Response;
    try {
      upstream = await fetch(candidate.url, {
        method,
        redirect: "follow",
        headers: {
          "User-Agent": "StepCOVNet-Web/1.0 (+https://stepcov.net)",
          Accept:
            "application/octet-stream, application/vnd.microsoft.portable-executable, application/zip, */*",
        },
        signal: controller.signal,
      });
    } catch {
      continue;
    } finally {
      clearTimeout(timer);
    }

    if (upstream.status === 404) {
      try {
        await upstream.body?.cancel();
      } catch {
        // Ignore stream cancellation error
      }
      continue;
    }

    if (!upstream.ok) {
      try {
        await upstream.body?.cancel();
      } catch {
        // Ignore stream cancellation error
      }
      return errorResponse(
        request,
        "Desktop download is temporarily unavailable. Please try again shortly.",
        502,
      );
    }

    const rawLength = upstream.headers.get("Content-Length");
    const validLength =
      rawLength && /^\d+$/.test(rawLength) ? rawLength : undefined;

    if (edgeCache && cacheReq) {
      const meta: CachedDownloadMeta = {
        url: candidate.url,
        filename: candidate.filename,
        channel: candidate.channel,
        contentType: candidate.contentType,
        ...(validLength ? { contentLength: validLength } : {}),
      };
      await runBackgroundOrAwait(
        ctx,
        edgeCache.put(
          cacheReq,
          new Response(JSON.stringify(meta), {
            status: 200,
            headers: {
              "Content-Type": "application/json; charset=utf-8",
              "Cache-Control": `public, max-age=${DOWNLOAD_CACHE_TTL_SEC}`,
            },
          }),
        ),
        "download_edge_cache_write_error",
      );
    }

    if (method === "HEAD") {
      await upstream.body?.cancel().catch(() => {});
    }

    return new Response(method === "HEAD" ? null : upstream.body, {
      status: 200,
      headers: buildDownloadResponseHeaders(
        {
          contentType: candidate.contentType,
          filename: candidate.filename,
          channel: candidate.channel,
          contentLength: validLength,
        },
        edgeCache ? "MISS" : undefined,
      ),
    });
  }

  return errorResponse(
    request,
    "The latest desktop build is currently publishing. Please retry in a few minutes, or use Google Colab or the CLI.",
    503,
    { "Retry-After": "120" },
  );
}
