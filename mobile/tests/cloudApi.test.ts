import { describe, expect, it, vi } from "vitest";
import {
  createMobileJob,
  fetchMobileChallenge,
  getMobileJobStatus,
  isCloudApiError,
  pollMobileJobUntilDone,
  resolveDevSecret,
  type CloudApiError,
} from "../src/services/cloudApi";
import { toFriendlyMobileError, UserFacingError } from "../src/services/userError";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("cloudApi", () => {
  it("never exposes a dev secret when release build flag is true", () => {
    expect(resolveDevSecret(true, "super-secret")).toBeNull();
    expect(resolveDevSecret(false, "dev-secret")).toBe("dev-secret");
    expect(resolveDevSecret(false, "   ")).toBeNull();
  });

  it("uses challenge + Play Integrity token in release mode and sends no dev secret header", async () => {
    const calls: Array<{ url: string; headers: Record<string, string> }> = [];
    const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const headers = (init?.headers ?? {}) as Record<string, string>;
      calls.push({ url, headers });
      if (url.endsWith("/api/mobile/challenge")) {
        return jsonResponse({ nonce: "nonce-123", expires_in_sec: 120 });
      }
      return jsonResponse({ job_id: "job-abc" });
    });

    const requestIntegrityToken = vi.fn(async (nonce: string) => `token-for-${nonce}`);

    const res = await createMobileJob(
      {
        audioBlob: new Blob([new Uint8Array([1, 2, 3])], { type: "audio/mpeg" }),
        filename: "My Track.mp3",
        title: "My Track",
        mimeType: "audio/mpeg",
      },
      {
        baseUrl: "https://stepcov.net/",
        fetchImpl: fetchImpl as unknown as typeof fetch,
        requestIntegrityToken,
        isReleaseBuildOverride: true,
        devSecretOverride: "should-never-be-sent",
      },
    );

    expect(res).toEqual({ job_id: "job-abc" });
    expect(requestIntegrityToken).toHaveBeenCalledWith("nonce-123");
    expect(calls[0].url).toBe("https://stepcov.net/api/mobile/challenge");
    expect(calls[1].url).toBe("https://stepcov.net/api/mobile/jobs");
    expect(calls[1].headers["X-Client-Platform"]).toBe("android");
    expect(calls[1].headers["X-Mobile-Nonce"]).toBe("nonce-123");
    expect(calls[1].headers["X-Play-Integrity-Token"]).toBe("token-for-nonce-123");
    expect(calls[1].headers["X-Mobile-Dev-Secret"]).toBeUndefined();
    expect(calls[1].headers["X-Audio-Filename"]).toBe(encodeURIComponent("My Track.mp3"));
    expect(calls[1].headers["X-Song-Title"]).toBe(encodeURIComponent("My Track"));
  });

  it("uses X-Mobile-Dev-Secret only when non-release build explicitly provides one", async () => {
    const fetchImpl = vi.fn(async () => jsonResponse({ job_id: "job-dev" }));
    const integritySpy = vi.fn(async () => "unused");

    const res = await createMobileJob(
      {
        audioBlob: new Blob([new Uint8Array([1, 2, 3])], { type: "audio/mpeg" }),
        filename: "dev.mp3",
        title: "Dev",
        mimeType: "audio/mpeg",
      },
      {
        fetchImpl: fetchImpl as unknown as typeof fetch,
        requestIntegrityToken: integritySpy,
        isReleaseBuildOverride: false,
        devSecretOverride: "local-dev-token",
      },
    );

    expect(res.job_id).toBe("job-dev");
    expect(integritySpy).not.toHaveBeenCalled();
    const sentInit = (fetchImpl.mock.calls as unknown[][])[0][1] as RequestInit;
    const sentHeaders = sentInit.headers as Record<string, string>;
    expect(sentHeaders["X-Mobile-Dev-Secret"]).toBe("local-dev-token");
    expect(sentHeaders["X-Play-Integrity-Token"]).toBeUndefined();
  });

  it("maps 429 quota and 403 auth errors cleanly", async () => {
    await expect(
      createMobileJob(
        {
          audioBlob: new Blob([new Uint8Array([1])]),
          filename: "a.mp3",
          title: "A",
          mimeType: "audio/mpeg",
        },
        {
          fetchImpl: (async () =>
            jsonResponse({ error: "Daily quota used" }, 429)) as typeof fetch,
          isReleaseBuildOverride: false,
          devSecretOverride: "dev",
        },
      ),
    ).rejects.toMatchObject({ status: 429, code: "quota", message: "Daily quota used" });

    await expect(
      createMobileJob(
        {
          audioBlob: new Blob([new Uint8Array([1])]),
          filename: "a.mp3",
          title: "A",
          mimeType: "audio/mpeg",
        },
        {
          fetchImpl: (async () =>
            jsonResponse({ error: "Bad signature" }, 403)) as typeof fetch,
          isReleaseBuildOverride: false,
          devSecretOverride: "dev",
        },
      ),
    ).rejects.toMatchObject({ status: 403, code: "auth", message: "Bad signature" });
  });

  it("retries transient 5xx poll failures and returns completed chart", async () => {
    let attempt = 0;
    const fetchImpl = vi.fn(async () => {
      attempt += 1;
      if (attempt === 1) return jsonResponse({ error: "glitch" }, 502);
      if (attempt === 2) return jsonResponse({ status: "running", stage: 1 });
      return jsonResponse({ status: "completed", sm_text: "#TITLE:Test;", bpm: 140 });
    });

    const result = await pollMobileJobUntilDone("job-1", {
      fetchImpl: fetchImpl as unknown as typeof fetch,
      sleepFn: async () => {},
      maxAttempts: 5,
    });

    expect(result.status).toBe("completed");
    expect(result.bpm).toBe(140);
    expect(fetchImpl).toHaveBeenCalledTimes(3);
  });

  it("keeps err.status intact without leaking raw HTTP codes into fallback user messages", async () => {
    await expect(
      fetchMobileChallenge({
        fetchImpl: (async () => new Response("Unavailable", { status: 503 })) as typeof fetch,
      }),
    ).rejects.toMatchObject({
      status: 503,
      code: "server",
      message: "Could not verify right now. Please try again.",
    });

    await expect(
      createMobileJob(
        {
          audioBlob: new Blob([new Uint8Array([1])]),
          filename: "a.mp3",
          title: "A",
          mimeType: "audio/mpeg",
        },
        {
          fetchImpl: (async () => new Response("Forbidden", { status: 403 })) as typeof fetch,
          isReleaseBuildOverride: false,
          devSecretOverride: "dev",
        },
      ),
    ).rejects.toMatchObject({
      status: 403,
      code: "auth",
      message: "Could not verify the app. Update StepCOVNet and try again.",
    });

    await expect(
      createMobileJob(
        {
          audioBlob: new Blob([new Uint8Array([1])]),
          filename: "a.mp3",
          title: "A",
          mimeType: "audio/mpeg",
        },
        {
          fetchImpl: (async () => new Response("Internal Error", { status: 500 })) as typeof fetch,
          isReleaseBuildOverride: false,
          devSecretOverride: "dev",
        },
      ),
    ).rejects.toMatchObject({
      status: 500,
      code: "server",
      message: "Could not upload your song right now. Please try again.",
    });

    await expect(
      createMobileJob(
        {
          audioBlob: new Blob([new Uint8Array([1])]),
          filename: "a.mp3",
          title: "A",
          mimeType: "audio/mpeg",
        },
        {
          fetchImpl: (async () => jsonResponse({})) as typeof fetch,
          isReleaseBuildOverride: false,
          devSecretOverride: "dev",
        },
      ),
    ).rejects.toMatchObject({
      status: 200,
      code: "server",
      message: "Could not start making your chart. Please try again.",
    });

    await expect(
      getMobileJobStatus("job-offline", {
        fetchImpl: (async () => {
          throw new TypeError("Failed to fetch");
        }) as typeof fetch,
      }),
    ).rejects.toMatchObject({
      code: "offline",
      message: "Lost connection while checking your chart. Check your internet and try again.",
    });

    await expect(
      pollMobileJobUntilDone("job-failed", {
        fetchImpl: (async () => jsonResponse({ status: "failed" })) as typeof fetch,
        sleepFn: async () => {},
        maxAttempts: 1,
      }),
    ).rejects.toMatchObject({
      code: "server",
      message: "Could not make a chart for this song. Please try again.",
    });

    await expect(
      pollMobileJobUntilDone("job-empty", {
        fetchImpl: (async () => jsonResponse({ status: "completed" })) as typeof fetch,
        sleepFn: async () => {},
        maxAttempts: 1,
      }),
    ).rejects.toMatchObject({
      code: "server",
      message: "Could not build a chart for this song. Please try again.",
    });

    await expect(
      pollMobileJobUntilDone("job-timeout", {
        fetchImpl: (async () => jsonResponse({ status: "running" })) as typeof fetch,
        sleepFn: async () => {},
        maxAttempts: 1,
      }),
    ).rejects.toMatchObject({
      code: "timeout",
      message: "This took longer than expected. Check your connection and try again.",
    });
  });

  it("surfaces offline errors when fetch rejects", async () => {
    await expect(
      createMobileJob(
        {
          audioBlob: new Blob([new Uint8Array([1])]),
          filename: "a.mp3",
          title: "A",
          mimeType: "audio/mpeg",
        },
        {
          fetchImpl: (async () => {
            throw new TypeError("Network error");
          }) as typeof fetch,
          isReleaseBuildOverride: false,
          devSecretOverride: "dev",
        },
      ),
    ).rejects.toMatchObject({ code: "offline" } satisfies Partial<CloudApiError>);
  });

  it("handles malformed 200 HTML proxy bodies and native Play Integrity exceptions cleanly without raw SyntaxError or SDK text", async () => {
    const html200 = () =>
      new Response("<html><body>Gateway Page</body></html>", {
        status: 200,
        headers: { "Content-Type": "text/html" },
      });

    await expect(
      fetchMobileChallenge({ fetchImpl: (async () => html200()) as typeof fetch }),
    ).rejects.toMatchObject({
      status: 200,
      code: "server",
      message: "Could not verify your device. Please try again.",
    });

    await expect(
      createMobileJob(
        {
          audioBlob: new Blob([new Uint8Array([1])]),
          filename: "a.mp3",
          title: "A",
          mimeType: "audio/mpeg",
        },
        {
          fetchImpl: (async () => html200()) as typeof fetch,
          isReleaseBuildOverride: false,
          devSecretOverride: "dev",
        },
      ),
    ).rejects.toMatchObject({
      status: 200,
      code: "server",
      message: "Could not start making your chart. Please try again.",
    });

    await expect(
      getMobileJobStatus("job-html", {
        fetchImpl: (async () => html200()) as typeof fetch,
      }),
    ).rejects.toMatchObject({
      status: 200,
      code: "server",
      message: "Could not check chart progress right now. Please try again.",
    });

    await expect(
      createMobileJob(
        {
          audioBlob: new Blob([new Uint8Array([1])]),
          filename: "a.mp3",
          title: "A",
          mimeType: "audio/mpeg",
        },
        {
          fetchImpl: (async () =>
            jsonResponse({ nonce: "nonce-123", expires_in_sec: 120 })) as typeof fetch,
          requestIntegrityToken: async () => {
            throw new Error("Play Integrity API error (-9): BINDING_ERROR");
          },
          isReleaseBuildOverride: true,
        },
      ),
    ).rejects.toMatchObject({
      code: "auth",
      message: "Could not verify the app. Update StepCOVNet and try again.",
    });

    // Native Capacitor/Android plugin rejections with a .code field must NEVER bypass sanitization
    await expect(
      createMobileJob(
        {
          audioBlob: new Blob([new Uint8Array([1])]),
          filename: "a.mp3",
          title: "A",
          mimeType: "audio/mpeg",
        },
        {
          fetchImpl: (async () =>
            jsonResponse({ nonce: "nonce-123", expires_in_sec: 120 })) as typeof fetch,
          requestIntegrityToken: async () => {
            throw { code: "-9", message: "Play Integrity API error (-9): BINDING_ERROR" };
          },
          isReleaseBuildOverride: true,
        },
      ),
    ).rejects.toMatchObject({
      code: "auth",
      message: "Could not verify the app. Update StepCOVNet and try again.",
    });

    // Unexpected status strings, arrays, or primitive JSON must fail immediately instead of hanging 90 polls
    for (const badBody of [{ status: "ok" }, { status: "" }, [], "running"]) {
      await expect(
        getMobileJobStatus("job-bad-shape", {
          fetchImpl: (async () => jsonResponse(badBody)) as typeof fetch,
        }),
      ).rejects.toMatchObject({
        status: 200,
        code: "server",
        message: "Could not check chart progress right now. Please try again.",
      });
    }

    // Non-string error/detail bodies and whitespace-only sm_text never coerce to "[object Object]"
    await expect(
      createMobileJob(
        {
          audioBlob: new Blob([new Uint8Array([1])]),
          filename: "a.mp3",
          title: "A",
          mimeType: "audio/mpeg",
        },
        {
          fetchImpl: (async () =>
            jsonResponse({ detail: [{ loc: ["body"], msg: "bad" }] }, 422)) as typeof fetch,
          isReleaseBuildOverride: false,
          devSecretOverride: "dev",
        },
      ),
    ).rejects.toMatchObject({
      status: 422,
      code: "server",
      message: "Could not upload your song right now. Please try again.",
    });

    await expect(
      pollMobileJobUntilDone("job-obj-err", {
        fetchImpl: (async () => jsonResponse({ status: "failed", error: { raw: 1 } })) as typeof fetch,
        sleepFn: async () => {},
        maxAttempts: 1,
      }),
    ).rejects.toMatchObject({
      code: "server",
      message: "Could not make a chart for this song. Please try again.",
    });

    await expect(
      pollMobileJobUntilDone("job-blank-sm", {
        fetchImpl: (async () => jsonResponse({ status: "completed", sm_text: "   \n  " })) as typeof fetch,
        sleepFn: async () => {},
        maxAttempts: 1,
      }),
    ).rejects.toMatchObject({
      code: "server",
      message: "Could not build a chart for this song. Please try again.",
    });

    // AbortSignal propagates cleanly through fetchMobileChallenge & requestIntegrityToken without misclassifying as "auth"
    const ac = new AbortController();
    ac.abort();
    const abortErr = new Error("Aborted");
    abortErr.name = "AbortError";
    await expect(
      createMobileJob(
        {
          audioBlob: new Blob([new Uint8Array([1])]),
          filename: "a.mp3",
          title: "A",
          mimeType: "audio/mpeg",
          signal: ac.signal,
        },
        {
          fetchImpl: (async (_u, init) => {
            expect(init?.signal).toBe(ac.signal);
            throw abortErr;
          }) as typeof fetch,
          isReleaseBuildOverride: true,
        },
      ),
    ).rejects.toBe(abortErr);

    const ac2 = new AbortController();
    await expect(
      createMobileJob(
        {
          audioBlob: new Blob([new Uint8Array([1])]),
          filename: "a.mp3",
          title: "A",
          mimeType: "audio/mpeg",
          signal: ac2.signal,
        },
        {
          fetchImpl: (async () =>
            jsonResponse({ nonce: "nonce-123", expires_in_sec: 120 })) as typeof fetch,
          requestIntegrityToken: async () => {
            ac2.abort();
            throw abortErr;
          },
          isReleaseBuildOverride: true,
        },
      ),
    ).rejects.toBe(abortErr);

    // toFriendlyMobileError allows branded UserFacingError / CloudApiError and sanitizes raw/empty errors
    expect(toFriendlyMobileError(new UserFacingError("Friendly message"), "Fallback")).toBe(
      "Friendly message",
    );
    expect(toFriendlyMobileError(new UserFacingError("   "), "Fallback")).toBe("Fallback");
    expect(toFriendlyMobileError(new TypeError("Failed to fetch"), "Fallback")).toBe("Fallback");
    expect(isCloudApiError({ code: "auth" })).toBe(false);
  });
});
