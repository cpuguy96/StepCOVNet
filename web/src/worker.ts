import {
  onRequest as downloadMethodNotAllowed,
  onRequestGet as downloadGet,
  onRequestHead as downloadHead,
  type DownloadEnv,
} from "../functions/api/download/[platform]";
import {
  onRequest as jobsMethodNotAllowed,
  onRequestPost as jobsPost,
  type JobsEnv,
} from "../functions/api/jobs";
import {
  onRequest as jobByIdMethodNotAllowed,
  onRequestGet as jobByIdGet,
  type JobPollEnv,
} from "../functions/api/jobs/[id]";

export interface WorkerEnv extends DownloadEnv, JobsEnv, JobPollEnv {
  ASSETS: Fetcher;
}

const SECURITY_HEADERS: ReadonlyArray<readonly [string, string]> = [
  ["X-Content-Type-Options", "nosniff"],
  ["X-Frame-Options", "DENY"],
  ["Referrer-Policy", "strict-origin-when-cross-origin"],
  ["Permissions-Policy", "camera=(), microphone=(), geolocation=()"],
];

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

function makePagesContext<Env>(
  request: Request,
  env: Env,
  ctx: ExecutionContext,
  params: Record<string, string>,
  pathname: string,
  assets: Fetcher,
) {
  return {
    request,
    env,
    params,
    functionPath: pathname,
    waitUntil: (promise: Promise<unknown>) => ctx.waitUntil(promise),
    // Fail-closed: never fall through to origin on unhandled API exceptions.
    passThroughOnException: () => {},
    next: (input?: Request | string, init?: RequestInit) =>
      input === undefined ? assets.fetch(request) : assets.fetch(input, init),
    data: {},
  };
}

async function routeApiRequest(
  request: Request,
  env: WorkerEnv,
  ctx: ExecutionContext,
  pathname: string,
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
    const fnCtx = makePagesContext(
      request,
      env,
      ctx,
      { platform },
      pathname,
      env.ASSETS,
    ) as unknown as Parameters<typeof downloadGet>[0];
    if (request.method === "GET") return withSecurityHeaders(await downloadGet(fnCtx));
    if (request.method === "HEAD") return withSecurityHeaders(await downloadHead(fnCtx));
    return withSecurityHeaders(await downloadMethodNotAllowed(fnCtx));
  }

  // Online upload job submission: /api/jobs
  if (pathname === "/api/jobs" || pathname === "/api/jobs/") {
    const fnCtx = makePagesContext(
      request,
      env,
      ctx,
      {},
      pathname,
      env.ASSETS,
    ) as unknown as Parameters<typeof jobsPost>[0];
    if (request.method === "POST") return withSecurityHeaders(await jobsPost(fnCtx));
    return withSecurityHeaders(await jobsMethodNotAllowed(fnCtx));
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
    const fnCtx = makePagesContext(
      request,
      env,
      ctx,
      { id },
      pathname,
      env.ASSETS,
    ) as unknown as Parameters<typeof jobByIdGet>[0];
    if (request.method === "GET") return withSecurityHeaders(await jobByIdGet(fnCtx));
    return withSecurityHeaders(await jobByIdMethodNotAllowed(fnCtx));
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
        return await routeApiRequest(request, env, ctx, pathname);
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

    return env.ASSETS.fetch(request);
  },
} satisfies ExportedHandler<WorkerEnv>;
