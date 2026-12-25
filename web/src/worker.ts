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
} from "../functions/api/jobs/[id]";

export interface WorkerEnv extends DownloadEnv, JobsEnv {
  ASSETS: Fetcher;
}

function jsonNotFound(error = "Not found.", status = 404): Response {
  return new Response(JSON.stringify({ error }), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
    },
  });
}

function makePagesContext<Env>(
  request: Request,
  env: Env,
  ctx: ExecutionContext,
  params: Record<string, string>,
  assets: Fetcher,
) {
  return {
    request,
    env,
    params,
    functionPath: new URL(request.url).pathname,
    waitUntil: (promise: Promise<unknown>) => ctx.waitUntil(promise),
    passThroughOnException: () => ctx.passThroughOnException(),
    next: () => assets.fetch(request),
    data: {},
  };
}

export default {
  async fetch(
    request: Request,
    env: WorkerEnv,
    ctx: ExecutionContext,
  ): Promise<Response> {
    const { pathname } = new URL(request.url);

    // Direct latest-release desktop bundle streaming: /api/download/:platform
    const downloadMatch = pathname.match(/^\/api\/download\/([^/]+)\/?$/);
    if (downloadMatch) {
      let platform: string;
      try {
        platform = decodeURIComponent(downloadMatch[1]);
      } catch {
        return jsonNotFound("Invalid platform encoding.", 400);
      }
      const fnCtx = makePagesContext(
        request,
        env,
        ctx,
        { platform },
        env.ASSETS,
      ) as unknown as Parameters<typeof downloadGet>[0];
      if (request.method === "GET") return downloadGet(fnCtx);
      if (request.method === "HEAD") return downloadHead(fnCtx);
      return downloadMethodNotAllowed(fnCtx);
    }

    // Online upload job submission: /api/jobs
    if (pathname === "/api/jobs" || pathname === "/api/jobs/") {
      const fnCtx = makePagesContext(
        request,
        env,
        ctx,
        {},
        env.ASSETS,
      ) as unknown as Parameters<typeof jobsPost>[0];
      if (request.method === "POST") return jobsPost(fnCtx);
      return jobsMethodNotAllowed(fnCtx);
    }

    // Online upload job status polling: /api/jobs/:id
    const jobMatch = pathname.match(/^\/api\/jobs\/([^/]+)\/?$/);
    if (jobMatch) {
      let id: string;
      try {
        id = decodeURIComponent(jobMatch[1]);
      } catch {
        return jsonNotFound("Invalid job ID encoding.", 400);
      }
      const fnCtx = makePagesContext(
        request,
        env,
        ctx,
        { id },
        env.ASSETS,
      ) as unknown as Parameters<typeof jobByIdGet>[0];
      if (request.method === "GET") return jobByIdGet(fnCtx);
      return jobByIdMethodNotAllowed(fnCtx);
    }

    if (pathname === "/api" || pathname.startsWith("/api/")) {
      return jsonNotFound();
    }

    return env.ASSETS.fetch(request);
  },
} satisfies ExportedHandler<WorkerEnv>;
