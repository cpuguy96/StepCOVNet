import {
  handleAudiusCachedChart,
  handleAudiusJobCreate,
  handleAudiusResolve,
  handleAudiusSearch,
  handleAudiusTrending,
} from "./routes/audius";
import {
  handleDesktopJobCreate,
  handleDesktopJobPoll,
} from "./routes/desktopJobs";
import { handleDownload, type DownloadEnv } from "./routes/download";
import {
  handleJobCreate,
  handleJobPoll,
  type JobPollEnv,
  type JobsEnv,
} from "./routes/jobs";
import { handleSampleMedia } from "./routes/media";
import {
  handleMobileChallenge,
  handleMobileJobCreate,
  handleMobileJobPoll,
  type MobileJobsEnv,
} from "./routes/mobileJobs";

export interface WorkerEnv
  extends DownloadEnv,
    JobsEnv,
    JobPollEnv,
    MobileJobsEnv {
  ASSETS: Fetcher;
}

const SECURITY_HEADERS: ReadonlyArray<readonly [string, string]> = [
  ["X-Content-Type-Options", "nosniff"],
  ["X-Frame-Options", "DENY"],
  ["Referrer-Policy", "strict-origin-when-cross-origin"],
  ["Permissions-Policy", "camera=(), microphone=(), geolocation=()"],
];

const DESKTOP_VERIFY_FRAME_ANCESTORS =
  "frame-ancestors http://127.0.0.1:* http://localhost:* https://stepcov.net";

function withDesktopVerifyHeaders(response: Response): Response {
  const headers = new Headers(response.headers);
  headers.delete("X-Frame-Options");
  headers.set("Content-Security-Policy", DESKTOP_VERIFY_FRAME_ANCESTORS);
  headers.set("Cache-Control", "no-store");
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("Referrer-Policy", "strict-origin-when-cross-origin");
  headers.set("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

function withSecurityHeaders(response: Response): Response {
  const headers = new Headers(response.headers);
  for (const [key, value] of SECURITY_HEADERS) {
    if (!headers.has(key)) {
      headers.set(key, value);
    }
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

function jsonError(error: string, status: number, method: string): Response {
  const headers = new Headers({
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
  });
  for (const [key, value] of SECURITY_HEADERS) {
    headers.set(key, value);
  }
  return new Response(method === "HEAD" ? null : JSON.stringify({ error }), {
    status,
    headers,
  });
}

async function routeApiRequest(
  request: Request,
  env: WorkerEnv,
  pathname: string,
  ctx: ExecutionContext,
): Promise<Response> {
  // Direct latest-release desktop bundle streaming: /api/download/:platform
  const downloadMatch = pathname.match(/^\/api\/download\/([^/]+)\/?$/);
  if (downloadMatch) {
    let platform: string;
    try {
      platform = decodeURIComponent(downloadMatch[1]);
    } catch {
      return jsonError("Invalid platform encoding.", 400, request.method);
    }
    return withSecurityHeaders(
      await handleDownload(request, env, platform, ctx),
    );
  }

  // Audius catalog browse, search, link resolve, instant cache lookup, and generation
  if (
    pathname === "/api/audius/trending" ||
    pathname === "/api/audius/trending/"
  ) {
    return withSecurityHeaders(await handleAudiusTrending(request, env));
  }

  if (pathname === "/api/audius/search" || pathname === "/api/audius/search/") {
    return withSecurityHeaders(await handleAudiusSearch(request, env));
  }

  if (
    pathname === "/api/audius/resolve" ||
    pathname === "/api/audius/resolve/"
  ) {
    return withSecurityHeaders(await handleAudiusResolve(request, env));
  }

  const audiusChartMatch = pathname.match(/^\/api\/audius\/chart\/([^/]+)\/?$/);
  if (audiusChartMatch) {
    let trackId: string;
    try {
      trackId = decodeURIComponent(audiusChartMatch[1]);
    } catch {
      return jsonError("Invalid song ID encoding.", 400, request.method);
    }
    return withSecurityHeaders(
      await handleAudiusCachedChart(request, env, trackId),
    );
  }

  if (pathname === "/api/audius/jobs" || pathname === "/api/audius/jobs/") {
    return withSecurityHeaders(await handleAudiusJobCreate(request, env, ctx));
  }

  // Online upload job submission: /api/jobs
  if (pathname === "/api/jobs" || pathname === "/api/jobs/") {
    return withSecurityHeaders(await handleJobCreate(request, env, ctx));
  }

  // Online upload job status polling: /api/jobs/:id
  const jobMatch = pathname.match(/^\/api\/jobs\/([^/]+)\/?$/);
  if (jobMatch) {
    let id: string;
    try {
      id = decodeURIComponent(jobMatch[1]);
    } catch {
      return jsonError("Invalid job ID encoding.", 400, request.method);
    }
    return withSecurityHeaders(await handleJobPoll(request, env, id, ctx));
  }

  // Desktop Studio online job submission: /api/desktop/jobs
  if (pathname === "/api/desktop/jobs" || pathname === "/api/desktop/jobs/") {
    return withSecurityHeaders(
      await handleDesktopJobCreate(request, env, ctx),
    );
  }

  // Desktop Studio online job status polling: /api/desktop/jobs/:id
  const desktopJobMatch = pathname.match(/^\/api\/desktop\/jobs\/([^/]+)\/?$/);
  if (desktopJobMatch) {
    let id: string;
    try {
      id = decodeURIComponent(desktopJobMatch[1]);
    } catch {
      return jsonError("Invalid job ID encoding.", 400, request.method);
    }
    return withSecurityHeaders(
      await handleDesktopJobPoll(request, env, id, ctx),
    );
  }

  // Mobile app attestation challenge: /api/mobile/challenge
  if (
    pathname === "/api/mobile/challenge" ||
    pathname === "/api/mobile/challenge/"
  ) {
    return withSecurityHeaders(await handleMobileChallenge(request, env));
  }

  // Mobile app job submission: /api/mobile/jobs
  if (pathname === "/api/mobile/jobs" || pathname === "/api/mobile/jobs/") {
    return withSecurityHeaders(
      await handleMobileJobCreate(request, env, fetch, ctx),
    );
  }

  // Mobile app job status polling: /api/mobile/jobs/:id
  const mobileJobMatch = pathname.match(/^\/api\/mobile\/jobs\/([^/]+)\/?$/);
  if (mobileJobMatch) {
    let id: string;
    try {
      id = decodeURIComponent(mobileJobMatch[1]);
    } catch {
      return jsonError("Invalid job ID encoding.", 400, request.method);
    }
    return withSecurityHeaders(
      await handleMobileJobPoll(request, env, id, fetch, ctx),
    );
  }

  return jsonError("Not found.", 404, request.method);
}

export default {
  async fetch(
    request: Request,
    env: WorkerEnv,
    ctx: ExecutionContext,
  ): Promise<Response> {
    const { pathname } = new URL(request.url);

    if (pathname === "/api" || pathname.startsWith("/api/")) {
      try {
        return await routeApiRequest(request, env, pathname, ctx);
      } catch (err) {
        console.error(
          JSON.stringify({
            event: "worker_api_error",
            pathname,
            method: request.method,
            message: err instanceof Error ? err.message : String(err),
          }),
        );
        return jsonError("Internal server error.", 500, request.method);
      }
    }

    if (pathname.startsWith("/samples/") && pathname.endsWith(".mp3")) {
      try {
        return withSecurityHeaders(await handleSampleMedia(request, env));
      } catch (err) {
        console.error(
          JSON.stringify({
            event: "worker_media_error",
            pathname,
            method: request.method,
            message: err instanceof Error ? err.message : String(err),
          }),
        );
        return jsonError("Internal server error.", 500, request.method);
      }
    }

    if (pathname === "/desktop-verify" || pathname === "/desktop-verify/") {
      return withDesktopVerifyHeaders(await env.ASSETS.fetch(request));
    }

    return env.ASSETS.fetch(request);
  },
} satisfies ExportedHandler<WorkerEnv>;
