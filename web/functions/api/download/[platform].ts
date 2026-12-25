export interface DownloadEnv {
  GITHUB_RELEASE_REPO?: string;
}

const DEFAULT_REPO = "cpuguy96/StepCOVNet";
const UPSTREAM_TIMEOUT_MS = 25_000;

interface PlatformSpec {
  readonly bundleId: string;
  readonly stableAsset: string;
  readonly nightlyAsset: string;
}

const PLATFORMS = new Map<string, PlatformSpec>([
  [
    "windows",
    {
      bundleId: "windows-x64",
      stableAsset: "StepCOVNet-Portable-windows-x64.zip",
      nightlyAsset: "StepCOVNet-Portable-nightly-windows-x64.zip",
    },
  ],
  [
    "macos",
    {
      bundleId: "macos-arm64",
      stableAsset: "StepCOVNet-Portable-macos-arm64.zip",
      nightlyAsset: "StepCOVNet-Portable-nightly-macos-arm64.zip",
    },
  ],
  [
    "linux",
    {
      bundleId: "linux-x64",
      stableAsset: "StepCOVNet-Portable-linux-x64.zip",
      nightlyAsset: "StepCOVNet-Portable-nightly-linux-x64.zip",
    },
  ],
]);

const SAFE_REPO_RE = /^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,38})\/(?!\.{1,2}$)[a-zA-Z0-9_.-]{1,100}$/;

function jsonError(
  error: string,
  status: number,
  extraHeaders?: Record<string, string>,
): Response {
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

function buildCandidates(
  repo: string,
  spec: PlatformSpec,
  channelParam: string | null,
): Array<{ url: string; filename: string; channel: "latest" | "nightly" }> {
  const base = `https://github.com/${repo}/releases/download`;
  const stable = {
    url: `${base}/latest/${spec.stableAsset}`,
    filename: spec.stableAsset,
    channel: "latest" as const,
  };
  const nightly = {
    url: `${base}/nightly/${spec.nightlyAsset}`,
    filename: spec.nightlyAsset,
    channel: "nightly" as const,
  };
  if (channelParam === "nightly") {
    return [nightly, stable];
  }
  return [stable, nightly];
}

async function handleDownload(
  context: EventContext<DownloadEnv, string, Record<string, unknown>>,
): Promise<Response> {
  const { request, env, params } = context;
  const rawPlatform = (
    Array.isArray(params.platform)
      ? params.platform[0]
      : String(params.platform || "")
  )
    .trim()
    .toLowerCase();

  const spec = PLATFORMS.get(rawPlatform);
  if (!spec) {
    return jsonError(
      "Unknown platform. Supported downloads: windows, macos, linux.",
      404,
    );
  }

  const repo = (env.GITHUB_RELEASE_REPO || DEFAULT_REPO).trim();
  if (!SAFE_REPO_RE.test(repo)) {
    return jsonError("Release repository is misconfigured.", 500);
  }

  const reqUrl = new URL(request.url);
  const channelParam = reqUrl.searchParams.get("channel");
  const candidates = buildCandidates(repo, spec, channelParam);
  const method = request.method === "HEAD" ? "HEAD" : "GET";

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
          Accept: "application/octet-stream, application/zip, */*",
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
      return jsonError(
        "Desktop bundle download is temporarily unavailable. Please try again shortly.",
        502,
      );
    }

    const headers = new Headers();
    headers.set("Content-Type", "application/zip");
    headers.set(
      "Content-Disposition",
      `attachment; filename="${candidate.filename}"`,
    );
    headers.set("Cache-Control", "public, max-age=300");
    headers.set("X-Content-Type-Options", "nosniff");
    headers.set("X-StepCOVNet-Channel", candidate.channel);
    const contentLength = upstream.headers.get("Content-Length");
    if (contentLength && /^\d+$/.test(contentLength)) {
      headers.set("Content-Length", contentLength);
    }

    return new Response(method === "HEAD" ? null : upstream.body, {
      status: 200,
      headers,
    });
  }

  return jsonError(
    "The latest desktop bundle is currently building. Please retry in a few minutes, or use Google Colab or the CLI.",
    503,
    { "Retry-After": "120" },
  );
}

export const onRequestGet: PagesFunction<DownloadEnv> = handleDownload;
export const onRequestHead: PagesFunction<DownloadEnv> = handleDownload;

export const onRequest: PagesFunction<DownloadEnv> = async () =>
  jsonError("Method not allowed.", 405, { Allow: "GET, HEAD" });
