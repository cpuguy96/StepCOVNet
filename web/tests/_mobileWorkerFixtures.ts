import { vi } from "vitest";
import type { WorkerEnv } from "../worker/index";
import {
  GOOGLE_OAUTH_TOKEN_URL,
  PLAY_INTEGRITY_DECODE_URL,
  PLAY_INTEGRITY_PACKAGE_NAME,
} from "../worker/lib/playIntegrity";
import type { MobileJobsEnv } from "../worker/routes/mobileJobs";

export interface MemoryKvRecord {
  value: string;
  expirationTtl?: number;
}


export function createMemoryKv(): {
  kv: KVNamespace;
  store: Map<string, MemoryKvRecord>;
} {
  const store = new Map<string, MemoryKvRecord>();
  const kv = {
    async get(key: string) {
      return store.get(key)?.value ?? null;
    },
    async put(
      key: string,
      value: string,
      options?: { expirationTtl?: number },
    ) {
      store.set(key, { value, expirationTtl: options?.expirationTtl });
    },
    async delete(key: string) {
      store.delete(key);
    },
  } as unknown as KVNamespace;
  return { kv, store };
}

export function arrayBufferToPem(buffer: ArrayBuffer, label: string): string {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  const b64 = btoa(binary);
  const lines = b64.match(/.{1,64}/g) ?? [];
  return `-----BEGIN ${label}-----\n${lines.join("\n")}\n-----END ${label}-----`;
}

export function base64UrlDecodeToBytes(input: string): Uint8Array<ArrayBuffer> {
  const padded = input
    .replace(/-/g, "+")
    .replace(/_/g, "/")
    .padEnd(Math.ceil(input.length / 4) * 4, "=");
  const binary = atob(padded);
  const buf = new ArrayBuffer(binary.length);
  const view = new Uint8Array(buf);
  for (let i = 0; i < binary.length; i++) {
    view[i] = binary.charCodeAt(i);
  }
  return view;
}

export function base64UrlDecodeJson(input: string): Record<string, unknown> {
  const text = new TextDecoder().decode(base64UrlDecodeToBytes(input));
  return JSON.parse(text) as Record<string, unknown>;
}

export async function createTestServiceAccount(): Promise<{
  serviceAccountJson: string;
  publicKey: CryptoKey;
}> {
  const pair = await crypto.subtle.generateKey(
    {
      name: "RSASSA-PKCS1-v1_5",
      modulusLength: 2048,
      publicExponent: new Uint8Array([1, 0, 1]),
      hash: "SHA-256",
    },
    true,
    ["sign", "verify"],
  );
  const pkcs8 = await crypto.subtle.exportKey("pkcs8", pair.privateKey);
  return {
    publicKey: pair.publicKey,
    serviceAccountJson: JSON.stringify({
      client_email: "play-integrity-test@stepcov.iam.gserviceaccount.com",
      private_key: arrayBufferToPem(pkcs8, "PRIVATE KEY"),
    }),
  };
}

export function makeExecCtx(): ExecutionContext {
  return {
    waitUntil: vi.fn(),
    passThroughOnException: vi.fn(),
    props: {},
  } as unknown as ExecutionContext;
}

export function makeWorkerEnv(overrides: Partial<WorkerEnv> = {}): WorkerEnv {
  return {
    ASSETS: {
      fetch: vi.fn(async () => new Response("asset", { status: 200 })),
    } as unknown as Fetcher,
    ...overrides,
  };
}

export function fullMobileEnv(
  serviceAccountJson: string,
  overrides: Partial<MobileJobsEnv> = {},
): MobileJobsEnv {
  const { kv } = createMemoryKv();
  return {
    UPLOAD_ENABLED: "true",
    RATE_LIMIT_KV: kv,
    MODAL_INGRESS_URL: "https://modal.example",
    MODAL_API_SECRET: "modal-secret-xyz",
    GOOGLE_PLAY_INTEGRITY_SA_JSON: serviceAccountJson,
    MOBILE_DEV_SECRET: "dev-secret-abc",
    ...overrides,
  };
}

export function makePlayIntegrityFetch(
  overrides: {
    packageName?: string;
    nonce?: string;
    appVerdict?: string;
    deviceVerdicts?: string[];
    oauthStatus?: number;
    expiresIn?: number;
    decodeStatus?: number;
    omitPayload?: boolean;
  } = {},
) {
  let oauthCalls = 0;
  let decodeCalls = 0;
  let lastAssertion = "";
  let lastAccessToken = "";

  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input.toString();
    if (url === GOOGLE_OAUTH_TOKEN_URL) {
      oauthCalls += 1;
      const bodyText = String(init?.body ?? "");
      const params = new URLSearchParams(bodyText);
      lastAssertion = params.get("assertion") ?? "";
      if ((overrides.oauthStatus ?? 200) !== 200) {
        return new Response(JSON.stringify({ error: "invalid_grant" }), {
          status: overrides.oauthStatus,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          access_token: `ya29.token-${oauthCalls}`,
          expires_in: overrides.expiresIn ?? 3600,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (url === PLAY_INTEGRITY_DECODE_URL) {
      decodeCalls += 1;
      const headers = new Headers(init?.headers);
      lastAccessToken = headers.get("Authorization") ?? "";
      if ((overrides.decodeStatus ?? 200) !== 200) {
        return new Response(JSON.stringify({ error: { message: "denied" } }), {
          status: overrides.decodeStatus,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (overrides.omitPayload) {
        return new Response(JSON.stringify({}), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          tokenPayloadExternal: {
            requestDetails: {
              requestPackageName:
                overrides.packageName ?? PLAY_INTEGRITY_PACKAGE_NAME,
              nonce: overrides.nonce ?? "expected-nonce-123456",
            },
            appIntegrity: {
              appRecognitionVerdict: overrides.appVerdict ?? "PLAY_RECOGNIZED",
            },
            deviceIntegrity: {
              deviceRecognitionVerdict: overrides.deviceVerdicts ?? [
                "MEETS_DEVICE_INTEGRITY",
              ],
            },
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    throw new Error(`Unexpected fetch URL: ${url}`);
  });

  return {
    fetchMock: fetchMock as unknown as typeof fetch,
    getStats: () => ({ oauthCalls, decodeCalls, lastAssertion, lastAccessToken }),
  };
}
