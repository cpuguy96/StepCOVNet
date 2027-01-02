import {
  lookupCachedAudiusChart,
  lookupCachedAudiusTrackIds,
  lookupCachedChart,
  personalizeCachedSm,
  putCachedAudiusChart,
  readAudioForCacheLookup,
  recordPendingJobMeta,
  runBackgroundOrAwait,
  SAFE_AUDIUS_TRACK_ID_RE,
  sanitizeSmTagValue,
} from "../lib/chartCache";
import {
  checkAndIncrementIpQuota,
  MAX_AUDIO_BYTES,
  peekIpQuota,
  verifyTurnstileToken,
} from "../lib/rateLimit";
import type { JobsEnv } from "./jobs";

export const AUDIUS_API_ORIGIN = "https://api.audius.co";
export const AUDIUS_APP_NAME = "StepCOVNet";
export const MAX_AUDIUS_DURATION_SEC = 360;
export const MIN_AUDIUS_DURATION_SEC = 10;
export const MAX_AUDIUS_RESULTS = 12;

export const AUDIUS_GENRES = [
  "Electronic",
  "Dance",
  "House",
  "Drum & Bass",
  "Techno",
  "Pop",
  "Hip-Hop/Rap",
  "All",
] as const;

export type AudiusGenre = (typeof AUDIUS_GENRES)[number];

export interface AudiusTrackSummary {
  id: string;
  title: string;
  artist: string;
  handle: string;
  genre: string;
  duration_sec: number;
  bpm: number | null;
  artwork_url: string | null;
  permalink_url: string;
  stream_url: string;
  cached: boolean;
}

interface RawAudiusTrack {
  id?: unknown;
  title?: unknown;
  genre?: unknown;
  duration?: unknown;
  bpm?: unknown;
  permalink?: unknown;
  is_streamable?: unknown;
  is_stream_gated?: unknown;
  is_available?: unknown;
  is_delete?: unknown;
  access?: { stream?: unknown } | null;
  artwork?: Record<string, unknown> | null;
  user?: { name?: unknown; handle?: unknown } | null;
}

interface NormalizedTrackRecord {
  track: Omit<AudiusTrackSummary, "cached">;
  playable: boolean;
  tooLong: boolean;
  tooShort: boolean;
}

const TURNSTILE_EXPECTED_ACTION = "generate_chart";
const SAFE_JOB_ID_RE = /^[\w-]{4,128}$/;
const DIGITS_ONLY_RE = /^\d+$/;
const IPV4_LITERAL_RE = /^(?:\d{1,3}\.){3}\d{1,3}$/;
const API_TIMEOUT_MS = 10_000;
const STREAM_TIMEOUT_MS = 20_000;
const POST_UPSTREAM_TIMEOUT_MS = 30_000;
const MAX_REDIRECT_HOPS = 5;
const MAX_JSON_BODY_BYTES = 4096;
const MAX_API_JSON_BYTES = 2 * 1024 * 1024;
const READ_BURST_LIMIT_PER_MIN = 90;
const READ_BURST_WINDOW_MS = 60_000;
const READ_BURST_MAX_BUCKETS = 2048;

const readBurstBuckets = new Map<string, { bucket: number; count: number }>();

/**
 * Best-effort zero-KV-write per-isolate burst guard for read-only Audius
 * catalog/cache routes so browsing & searching never exhaust Workers Free's
 * 1,000 KV writes/day limit.
 */
export function checkReadBurstLimit(
  clientIp: string,
  nowMs = Date.now(),
  buckets = readBurstBuckets,
): { allowed: boolean; retryAfterSec: number } {
  const safeIp = clientIp.trim() || "unknown";
  const currentBucket = Math.floor(nowMs / READ_BURST_WINDOW_MS);
  const existing = buckets.get(safeIp);

  if (existing && existing.bucket === currentBucket) {
    if (existing.count >= READ_BURST_LIMIT_PER_MIN) {
      const nextWindowMs = (currentBucket + 1) * READ_BURST_WINDOW_MS;
      return {
        allowed: false,
        retryAfterSec: Math.max(1, Math.ceil((nextWindowMs - nowMs) / 1000)),
      };
    }
    existing.count += 1;
    return { allowed: true, retryAfterSec: 0 };
  }

  if (buckets.size >= READ_BURST_MAX_BUCKETS) {
    for (const [k, v] of buckets) {
      if (v.bucket < currentBucket) {
        buckets.delete(k);
      }
      if (buckets.size < READ_BURST_MAX_BUCKETS) break;
    }
    if (buckets.size >= READ_BURST_MAX_BUCKETS) {
      const oldestKey = buckets.keys().next().value;
      if (oldestKey !== undefined) buckets.delete(oldestKey);
    }
  }

  buckets.set(safeIp, { bucket: currentBucket, count: 1 });
  return { allowed: true, retryAfterSec: 0 };
}

export function resetReadBurstBucketsForTests(): void {
  readBurstBuckets.clear();
}

function getEdgeCache(): Cache | null {
  return typeof caches !== "undefined" && "default" in caches
    ? (caches as unknown as { default: Cache }).default
    : null;
}

const ALLOWED_GENRE_SET = new Set<string>(AUDIUS_GENRES);

function jsonResponse(
  body: unknown,
  status = 200,
  extraHeaders?: Record<string, string>,
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      ...extraHeaders,
    },
  });
}

function isSameOrigin(request: Request): boolean {
  const origin = request.headers.get("Origin");
  if (!origin) return true;
  try {
    return new URL(origin).origin === new URL(request.url).origin;
  } catch {
    return false;
  }
}

export function isSafeAudiusTrackId(raw: string): boolean {
  return SAFE_AUDIUS_TRACK_ID_RE.test(raw);
}

/**
 * Verify a URL is an HTTPS public domain target (no loopback, IP literals,
 * trailing-dot bypasses, credentials, non-443 ports, private local suffixes,
 * or self-origin loopbacks) to prevent SSRF.
 */
export function isSafePublicHttpsUrl(
  raw: string,
  forbiddenHost?: string,
): boolean {
  if (!raw || raw.length > 2048) return false;
  let parsed: URL;
  try {
    parsed = new URL(raw);
  } catch {
    return false;
  }
  if (parsed.protocol !== "https:") return false;
  if (parsed.username || parsed.password) return false;
  if (parsed.port !== "" && parsed.port !== "443") return false;
  const host = parsed.hostname.toLowerCase().replace(/\.+$/, "");
  if (
    !host ||
    !host.includes(".") ||
    host.startsWith(".") ||
    host.includes("..")
  ) {
    return false;
  }
  if (host.startsWith("[") || host.includes(":")) return false;
  if (IPV4_LITERAL_RE.test(host)) return false;
  if (
    host === "localhost" ||
    host.endsWith(".localhost") ||
    host.endsWith(".local") ||
    host.endsWith(".internal") ||
    host.endsWith(".arpa")
  ) {
    return false;
  }
  if (forbiddenHost) {
    const normalizedForbidden = forbiddenHost.toLowerCase().replace(/\.+$/, "");
    if (normalizedForbidden && host === normalizedForbidden) {
      return false;
    }
  }
  return true;
}

/**
 * Read a ReadableStream as UTF-8 text while strictly enforcing a byte cap
 * (protects Workers' 128 MB isolate RAM from unbounded chunked payloads).
 */
async function readBoundedUtf8(
  body: ReadableStream<Uint8Array> | null,
  maxBytes: number,
): Promise<string> {
  if (!body) return "";
  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    while (true) {
      const step = await reader.read();
      if (step.done) break;
      const chunk = step.value;
      if (!chunk || chunk.byteLength === 0) continue;
      if (total + chunk.byteLength > maxBytes) {
        try {
          await reader.cancel();
        } catch {
          // Ignore cancel error on cap breach
        }
        throw new Error("PAYLOAD_TOO_LARGE");
      }
      chunks.push(chunk);
      total += chunk.byteLength;
    }
  } finally {
    reader.releaseLock();
  }
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return new TextDecoder().decode(merged);
}

/**
 * Validate and canonicalize a pasted Audius web track link (`https://audius.co/<handle>/<slug>`).
 * Rejects non-Audius hosts and single-segment profile URLs cleanly.
 */
export function parseAudiusWebUrl(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 512) return null;
  let candidate = trimmed;
  if (/^(?:www\.)?audius\.co\//i.test(candidate)) {
    candidate = `https://${candidate}`;
  }
  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    return null;
  }
  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    return null;
  }
  if (parsed.username || parsed.password) return null;
  const host = parsed.hostname.toLowerCase();
  if (host !== "audius.co" && host !== "www.audius.co") {
    return null;
  }
  const segments = parsed.pathname
    .split("/")
    .map((s) => s.trim())
    .filter(Boolean);
  if (segments.length < 2) return null;
  // Reject playlists/albums upfront so resolve stays track-focused
  if (segments[1].toLowerCase() === "playlist" || segments[1].toLowerCase() === "album") {
    return null;
  }
  return `https://audius.co/${segments.map((s) => encodeURIComponent(decodeSafe(s))).join("/")}`;
}

function decodeSafe(segment: string): string {
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}

function cleanText(raw: unknown, maxLen: number, fallback = ""): string {
  if (typeof raw !== "string") return fallback;
  const cleaned = raw
    .replace(/[\r\n\t]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, maxLen);
  return cleaned || fallback;
}

export function normalizeAudiusTrack(raw: unknown): NormalizedTrackRecord | null {
  if (!raw || typeof raw !== "object") return null;
  const item = raw as RawAudiusTrack;
  const id = typeof item.id === "string" ? item.id.trim() : "";
  if (!isSafeAudiusTrackId(id)) return null;

  const title = cleanText(item.title, 120);
  if (!title) return null;

  const rawDuration =
    typeof item.duration === "number" && Number.isFinite(item.duration)
      ? Math.round(item.duration)
      : 0;
  const bpm =
    typeof item.bpm === "number" && Number.isFinite(item.bpm) && item.bpm > 0
      ? Math.round(item.bpm)
      : null;

  const handle = cleanText(item.user?.handle, 64);
  const artist = cleanText(item.user?.name, 80) || handle || "Audius Artist";
  const genre = cleanText(item.genre, 40);

  const rawArtwork =
    typeof item.artwork?.["150x150"] === "string"
      ? item.artwork["150x150"]
      : typeof item.artwork?.["480x480"] === "string"
        ? item.artwork["480x480"]
        : "";
  const artworkUrl = isSafePublicHttpsUrl(rawArtwork) ? rawArtwork : null;

  const rawPermalink =
    typeof item.permalink === "string"
      ? item.permalink.replace(/[\r\n\t\s]+/g, "").trim()
      : "";
  const candidatePermalink =
    rawPermalink.startsWith("/") && !rawPermalink.startsWith("//")
      ? `https://audius.co${rawPermalink}`
      : "";
  const permalinkUrl =
    candidatePermalink && isSafePublicHttpsUrl(candidatePermalink)
      ? candidatePermalink
      : "https://audius.co";

  const streamUrl = `${AUDIUS_API_ORIGIN}/v1/tracks/${encodeURIComponent(id)}/stream?app_name=${AUDIUS_APP_NAME}`;

  const playable =
    item.is_streamable !== false &&
    item.is_stream_gated !== true &&
    item.is_available !== false &&
    item.is_delete !== true &&
    item.access?.stream !== false;

  return {
    track: {
      id,
      title,
      artist,
      handle,
      genre,
      duration_sec: rawDuration,
      bpm,
      artwork_url: artworkUrl,
      permalink_url: permalinkUrl,
      stream_url: streamUrl,
    },
    playable,
    tooLong: rawDuration > MAX_AUDIUS_DURATION_SEC,
    tooShort: rawDuration < MIN_AUDIUS_DURATION_SEC,
  };
}

function createByteLimitedStream(
  body: ReadableStream<Uint8Array>,
  maxBytes: number,
  onLimitExceeded: () => void,
): ReadableStream<Uint8Array> {
  let received = 0;
  const transformer = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      received += chunk.byteLength;
      if (received > maxBytes) {
        onLimitExceeded();
        controller.error(new Error("PAYLOAD_TOO_LARGE"));
        return;
      }
      controller.enqueue(chunk);
    },
  });
  return body.pipeThrough(transformer);
}

/**
 * Follow HTTP redirects manually (up to 5 hops), enforcing `isSafePublicHttpsUrl`
 * on every target so upstream redirects can never pivot into private/internal networks.
 */
async function fetchWithSafeRedirects(
  initialUrl: string,
  fetchImpl: typeof fetch,
  timeoutMs: number,
  forbiddenHost?: string,
): Promise<Response> {
  let currentUrl = initialUrl;
  const deadline = AbortSignal.timeout(timeoutMs);

  for (let hop = 0; hop <= MAX_REDIRECT_HOPS; hop++) {
    if (!isSafePublicHttpsUrl(currentUrl, forbiddenHost)) {
      throw new Error("UNSAFE_UPSTREAM_URL");
    }
    const res = await fetchImpl(currentUrl, {
      method: "GET",
      headers: { Accept: "*/*" },
      redirect: "manual",
      signal: deadline,
    });
    if (
      res.status === 301 ||
      res.status === 302 ||
      res.status === 303 ||
      res.status === 307 ||
      res.status === 308
    ) {
      const location = res.headers.get("Location");
      try {
        await res.body?.cancel();
      } catch {
        // Ignore body cancellation errors on redirects
      }
      if (!location) {
        throw new Error("INVALID_REDIRECT");
      }
      let nextUrl: string;
      try {
        nextUrl = new URL(location, currentUrl).toString();
      } catch {
        throw new Error("INVALID_REDIRECT");
      }
      currentUrl = nextUrl;
      continue;
    }
    return res;
  }
  throw new Error("TOO_MANY_REDIRECTS");
}

async function fetchAudiusJson(
  url: string,
  fetchImpl: typeof fetch,
  forbiddenHost?: string,
): Promise<{ ok: boolean; status: number; data: unknown }> {
  const res = await fetchWithSafeRedirects(
    url,
    fetchImpl,
    API_TIMEOUT_MS,
    forbiddenHost,
  );
  if (!res.ok) {
    try {
      await res.body?.cancel();
    } catch {
      // ignore
    }
    return { ok: false, status: res.status, data: null };
  }
  const contentType = (res.headers.get("Content-Type") || "").toLowerCase();
  if (contentType && !contentType.includes("json")) {
    try {
      await res.body?.cancel();
    } catch {
      // ignore
    }
    return { ok: false, status: 502, data: null };
  }
  try {
    const rawText = await readBoundedUtf8(res.body, MAX_API_JSON_BYTES);
    const json = JSON.parse(rawText) as { data?: unknown };
    return { ok: true, status: res.status, data: json?.data ?? null };
  } catch {
    return { ok: false, status: 502, data: null };
  }
}

async function annotateCachedFlags(
  env: JobsEnv,
  tracks: ReadonlyArray<Omit<AudiusTrackSummary, "cached">>,
): Promise<AudiusTrackSummary[]> {
  const cachedIds = await lookupCachedAudiusTrackIds(
    env,
    tracks.map((t) => t.id),
  );
  return tracks.map((t) => ({
    ...t,
    cached: cachedIds.has(t.id),
  }));
}

async function guardReadEndpoint(
  request: Request,
  env: JobsEnv,
): Promise<Response | null> {
  if (request.method !== "GET") {
    return jsonResponse({ error: "Method not allowed." }, 405, {
      Allow: "GET",
    });
  }
  if (env.UPLOAD_ENABLED !== "true") {
    return jsonResponse({ error: "Song browsing is coming soon." }, 503);
  }
  if (!isSameOrigin(request)) {
    return jsonResponse({ error: "Cross-origin requests are not allowed." }, 403);
  }
  const fetchSite = (request.headers.get("Sec-Fetch-Site") || "").toLowerCase();
  if (fetchSite === "cross-site") {
    return jsonResponse({ error: "Cross-site requests are not allowed." }, 403);
  }
  const clientIp = request.headers.get("CF-Connecting-IP") || "";
  const burst = checkReadBurstLimit(clientIp);
  if (!burst.allowed) {
    return jsonResponse(
      {
        error: "Too many requests. Please slow down.",
        retry_after_sec: burst.retryAfterSec,
      },
      429,
      { "Retry-After": String(burst.retryAfterSec) },
    );
  }
  return null;
}

/**
 * GET /api/audius/trending?genre=Electronic
 */
export async function handleAudiusTrending(
  request: Request,
  env: JobsEnv,
  fetchImpl: typeof fetch = fetch,
): Promise<Response> {
  const blocked = await guardReadEndpoint(request, env);
  if (blocked) return blocked;

  const url = new URL(request.url);
  const selfHost = url.hostname;
  const rawGenre = (url.searchParams.get("genre") || "Electronic").trim();
  const genre: AudiusGenre = ALLOWED_GENRE_SET.has(rawGenre)
    ? (rawGenre as AudiusGenre)
    : "Electronic";

  const params = new URLSearchParams({
    limit: "25",
    time: "week",
    app_name: AUDIUS_APP_NAME,
  });
  if (genre !== "All") {
    params.set("genre", genre);
  }

  let eligible: Array<Omit<AudiusTrackSummary, "cached">> | null = null;
  const edgeCache = getEdgeCache();
  const edgeCacheKey = new Request(
    `https://edge-cache.stepcov.net/audius/trending?genre=${encodeURIComponent(genre)}`,
    { method: "GET" },
  );
  if (edgeCache) {
    try {
      const cachedRes = await edgeCache.match(edgeCacheKey);
      if (cachedRes) {
        const parsed = (await cachedRes.json()) as Array<
          Omit<AudiusTrackSummary, "cached">
        >;
        if (Array.isArray(parsed)) {
          eligible = parsed;
        }
      }
    } catch {
      eligible = null;
    }
  }

  if (!eligible) {
    let upstream: { ok: boolean; status: number; data: unknown };
    try {
      upstream = await fetchAudiusJson(
        `${AUDIUS_API_ORIGIN}/v1/tracks/trending?${params.toString()}`,
        fetchImpl,
        selfHost,
      );
    } catch {
      return jsonResponse(
        { error: "Could not load trending songs right now. Please try again." },
        502,
      );
    }
    if (!upstream.ok || !Array.isArray(upstream.data)) {
      return jsonResponse(
        { error: "Could not load trending songs right now. Please try again." },
        502,
      );
    }

    eligible = [];
    for (const item of upstream.data) {
      const norm = normalizeAudiusTrack(item);
      if (!norm || !norm.playable || norm.tooLong || norm.tooShort) continue;
      eligible.push(norm.track);
      if (eligible.length >= MAX_AUDIUS_RESULTS) break;
    }

    if (edgeCache) {
      try {
        await edgeCache.put(
          edgeCacheKey,
          new Response(JSON.stringify(eligible), {
            headers: {
              "Content-Type": "application/json; charset=utf-8",
              "Cache-Control": "public, max-age=60",
            },
          }),
        );
      } catch {
        // Ignore edge cache put errors
      }
    }
  }

  const tracks = await annotateCachedFlags(env, eligible);
  return jsonResponse({ genre, tracks }, 200, {
    "Cache-Control": "public, max-age=60",
  });
}

/**
 * GET /api/audius/search?q=...
 */
export async function handleAudiusSearch(
  request: Request,
  env: JobsEnv,
  fetchImpl: typeof fetch = fetch,
): Promise<Response> {
  const blocked = await guardReadEndpoint(request, env);
  if (blocked) return blocked;

  const url = new URL(request.url);
  const query = (url.searchParams.get("q") || "").trim().slice(0, 120);
  if (query.length < 1) {
    return jsonResponse({ error: "Enter a song or artist name to search." }, 400);
  }

  const params = new URLSearchParams({
    query,
    limit: "25",
    app_name: AUDIUS_APP_NAME,
  });

  let eligible: Array<Omit<AudiusTrackSummary, "cached">> | null = null;
  const edgeCache = getEdgeCache();
  const edgeCacheKey = new Request(
    `https://edge-cache.stepcov.net/audius/search?q=${encodeURIComponent(query.toLowerCase())}`,
    { method: "GET" },
  );
  if (edgeCache) {
    try {
      const cachedRes = await edgeCache.match(edgeCacheKey);
      if (cachedRes) {
        const parsed = (await cachedRes.json()) as Array<
          Omit<AudiusTrackSummary, "cached">
        >;
        if (Array.isArray(parsed)) {
          eligible = parsed;
        }
      }
    } catch {
      eligible = null;
    }
  }

  if (!eligible) {
    let upstream: { ok: boolean; status: number; data: unknown };
    try {
      upstream = await fetchAudiusJson(
        `${AUDIUS_API_ORIGIN}/v1/tracks/search?${params.toString()}`,
        fetchImpl,
        url.hostname,
      );
    } catch {
      return jsonResponse(
        { error: "Could not search songs right now. Please try again." },
        502,
      );
    }
    if (!upstream.ok || !Array.isArray(upstream.data)) {
      return jsonResponse(
        { error: "Could not search songs right now. Please try again." },
        502,
      );
    }

    eligible = [];
    for (const item of upstream.data) {
      const norm = normalizeAudiusTrack(item);
      if (!norm || !norm.playable || norm.tooLong || norm.tooShort) continue;
      eligible.push(norm.track);
      if (eligible.length >= MAX_AUDIUS_RESULTS) break;
    }

    if (edgeCache) {
      try {
        await edgeCache.put(
          edgeCacheKey,
          new Response(JSON.stringify(eligible), {
            headers: {
              "Content-Type": "application/json; charset=utf-8",
              "Cache-Control": "public, max-age=30",
            },
          }),
        );
      } catch {
        // Ignore edge cache put errors
      }
    }
  }

  const tracks = await annotateCachedFlags(env, eligible);
  return jsonResponse({ query, tracks }, 200);
}

/**
 * GET /api/audius/resolve?url=https://audius.co/...
 */
export async function handleAudiusResolve(
  request: Request,
  env: JobsEnv,
  fetchImpl: typeof fetch = fetch,
): Promise<Response> {
  const blocked = await guardReadEndpoint(request, env);
  if (blocked) return blocked;

  const url = new URL(request.url);
  const rawUrl = url.searchParams.get("url") || "";
  const canonical = parseAudiusWebUrl(rawUrl);
  if (!canonical) {
    return jsonResponse(
      {
        error:
          "Paste a direct audius.co song link, or search by song or artist name.",
      },
      400,
    );
  }

  const params = new URLSearchParams({
    url: canonical,
    app_name: AUDIUS_APP_NAME,
  });

  let upstream: { ok: boolean; status: number; data: unknown };
  try {
    upstream = await fetchAudiusJson(
      `${AUDIUS_API_ORIGIN}/v1/resolve?${params.toString()}`,
      fetchImpl,
      url.hostname,
    );
  } catch {
    return jsonResponse(
      { error: "Could not look up that Audius link right now. Please try again." },
      502,
    );
  }

  if (upstream.status === 404) {
    return jsonResponse(
      { error: "We couldn't find a song at that Audius link." },
      404,
    );
  }
  if (!upstream.ok || !upstream.data || Array.isArray(upstream.data)) {
    return jsonResponse(
      { error: "Paste a direct Audius song link rather than a profile or playlist." },
      400,
    );
  }

  const norm = normalizeAudiusTrack(upstream.data);
  if (!norm) {
    return jsonResponse(
      { error: "Paste a direct Audius song link rather than a profile or playlist." },
      400,
    );
  }
  if (!norm.playable) {
    return jsonResponse(
      { error: "This song isn't open for streaming in third-party apps." },
      422,
    );
  }
  if (norm.tooLong) {
    return jsonResponse(
      {
        error:
          "Choose a song that's 6 minutes or shorter, or use the free offline app.",
      },
      422,
    );
  }
  if (norm.tooShort) {
    return jsonResponse(
      { error: "This clip is too short to build a chart." },
      422,
    );
  }

  const [track] = await annotateCachedFlags(env, [norm.track]);
  return jsonResponse({ track }, 200);
}

/**
 * GET /api/audius/chart/:trackId
 * Fast instant-play cache lookup for already-generated Audius tracks.
 */
export async function handleAudiusCachedChart(
  request: Request,
  env: JobsEnv,
  rawTrackId: string,
): Promise<Response> {
  const blocked = await guardReadEndpoint(request, env);
  if (blocked) return blocked;

  if (!isSafeAudiusTrackId(rawTrackId)) {
    return jsonResponse({ error: "Invalid song ID." }, 400);
  }

  const cached = await lookupCachedAudiusChart(env, rawTrackId);
  if (!cached) {
    return jsonResponse({ cached: false }, 404, {
      "X-StepCOVNet-Cache": "MISS",
    });
  }

  const url = new URL(request.url);
  const rawTitle = (url.searchParams.get("title") || "").trim();
  const title = rawTitle ? sanitizeSmTagValue(rawTitle) : "Untitled Song";

  return jsonResponse(
    {
      status: "completed",
      sm_text: personalizeCachedSm(cached.sm_text, title),
      title: rawTitle ? title : "",
      bpm: cached.bpm,
      duration_sec: cached.duration_sec,
      preset_version: cached.preset_version,
      cached: true,
    },
    200,
    { "X-StepCOVNet-Cache": "HIT" },
  );
}

/**
 * POST /api/audius/jobs
 * Fetches a verified streamable Audius track server-side (<= 6 min, <= 25 MB),
 * checks both track-ID and SHA-256 caches, and forwards misses to Modal `/jobs`.
 */
export async function handleAudiusJobCreate(
  request: Request,
  env: JobsEnv,
  ctx?: ExecutionContext,
  fetchImpl: typeof fetch = fetch,
): Promise<Response> {
  if (request.method !== "POST") {
    return jsonResponse({ error: "Method not allowed." }, 405, {
      Allow: "POST",
    });
  }

  if (env.UPLOAD_ENABLED !== "true") {
    return jsonResponse({ error: "Song generation is coming soon." }, 503);
  }

  const configuredHostnames = (env.TURNSTILE_HOSTNAMES ?? "")
    .split(",")
    .map((h) => h.trim().toLowerCase())
    .filter(Boolean);

  const modalIngressUrl =
    env.MODAL_INGRESS_URL?.trim().replace(/\/+$/, "") || "";
  const modalApiSecret = env.MODAL_API_SECRET?.trim() || "";
  const turnstileSecretKey = env.TURNSTILE_SECRET_KEY?.trim() || "";

  if (
    !modalIngressUrl ||
    !modalApiSecret ||
    !turnstileSecretKey ||
    configuredHostnames.length === 0 ||
    !env.RATE_LIMIT_KV
  ) {
    return jsonResponse(
      { error: "Live generation backend is not configured yet." },
      503,
    );
  }

  if (!isSameOrigin(request)) {
    return jsonResponse(
      { error: "Cross-origin requests are not allowed." },
      403,
    );
  }

  const bodyLenHeader = request.headers.get("Content-Length");
  if (bodyLenHeader !== null) {
    const trimmed = bodyLenHeader.trim();
    if (!DIGITS_ONLY_RE.test(trimmed)) {
      return jsonResponse({ error: "Invalid request body." }, 400);
    }
    if (Number.parseInt(trimmed, 10) > MAX_JSON_BODY_BYTES) {
      return jsonResponse({ error: "Request body is too large." }, 413);
    }
  }

  let bodyText: string;
  try {
    bodyText = await readBoundedUtf8(request.body, MAX_JSON_BODY_BYTES);
  } catch (err) {
    if (err instanceof Error && err.message === "PAYLOAD_TOO_LARGE") {
      return jsonResponse({ error: "Request body is too large." }, 413);
    }
    return jsonResponse({ error: "Invalid request body." }, 400);
  }

  let parsedBody: { track_id?: unknown; title?: unknown };
  try {
    parsedBody = JSON.parse(bodyText) as { track_id?: unknown; title?: unknown };
  } catch {
    return jsonResponse({ error: "Invalid JSON request body." }, 400);
  }

  const trackId =
    typeof parsedBody.track_id === "string" ? parsedBody.track_id.trim() : "";
  if (!isSafeAudiusTrackId(trackId)) {
    return jsonResponse({ error: "Invalid song ID." }, 400);
  }

  const clientIp = request.headers.get("CF-Connecting-IP") || "";
  const turnstileToken = request.headers.get("X-Turnstile-Token") || "";
  const expectedHostnames = new Set(configuredHostnames);

  const turnstileOk = await verifyTurnstileToken(
    turnstileSecretKey,
    turnstileToken,
    clientIp,
    fetchImpl,
    {
      expectedAction: TURNSTILE_EXPECTED_ACTION,
      expectedHostnames,
    },
  );
  if (!turnstileOk) {
    return jsonResponse(
      { error: "Security check failed. Please try again." },
      403,
    );
  }

  const hintTitle =
    typeof parsedBody.title === "string" && parsedBody.title.trim()
      ? sanitizeSmTagValue(parsedBody.title)
      : "";

  // Re-check track-ID cache in case another user finished this track while verifying
  if (env.CHART_CACHE_KV) {
    const cachedByTrack = await lookupCachedAudiusChart(env, trackId);
    if (cachedByTrack) {
      const burst = checkReadBurstLimit(clientIp);
      if (!burst.allowed) {
        return jsonResponse(
          {
            error: "Too many requests. Please slow down.",
            retry_after_sec: burst.retryAfterSec,
          },
          429,
          { "Retry-After": String(burst.retryAfterSec) },
        );
      }
      const resolvedTitle = hintTitle || "Untitled Song";
      return jsonResponse(
        {
          status: "completed",
          sm_text: personalizeCachedSm(cachedByTrack.sm_text, resolvedTitle),
          title: hintTitle,
          bpm: cachedByTrack.bpm,
          duration_sec: cachedByTrack.duration_sec,
          preset_version: cachedByTrack.preset_version,
          cached: true,
        },
        200,
        { "X-StepCOVNet-Cache": "HIT" },
      );
    }
  }

  const selfHost = new URL(request.url).hostname;

  // Peek quota before fetching up to 25 MB of external audio so already-exhausted
  // callers cannot force repeated uncached Worker stream ingress.
  const quotaPeek = await peekIpQuota(env.RATE_LIMIT_KV, clientIp);
  if (!quotaPeek.allowed) {
    const errorMsg =
      quotaPeek.reason === "global_daily"
        ? "Today's free online generation capacity is full and resets at midnight UTC. Download the free offline app or use Google Colab for unlimited charts."
        : "Online generation quota reached. Download the free offline app or use Google Colab for unlimited charts.";
    return jsonResponse(
      {
        error: errorMsg,
        retry_after_sec: quotaPeek.retryAfterSec,
      },
      429,
      { "Retry-After": String(quotaPeek.retryAfterSec) },
    );
  }

  // Fetch authoritative track metadata directly from api.audius.co
  let metaUpstream: { ok: boolean; status: number; data: unknown };
  try {
    metaUpstream = await fetchAudiusJson(
      `${AUDIUS_API_ORIGIN}/v1/tracks/${encodeURIComponent(trackId)}?app_name=${AUDIUS_APP_NAME}`,
      fetchImpl,
      selfHost,
    );
  } catch {
    return jsonResponse(
      { error: "Could not load this song from Audius. Please try again." },
      502,
    );
  }
  if (metaUpstream.status === 404) {
    return jsonResponse({ error: "That song is no longer available on Audius." }, 404);
  }
  if (!metaUpstream.ok) {
    return jsonResponse(
      { error: "Could not load this song from Audius. Please try again." },
      502,
    );
  }

  const norm = normalizeAudiusTrack(metaUpstream.data);
  if (!norm || !norm.playable) {
    return jsonResponse(
      { error: "This song isn't open for streaming in third-party apps." },
      422,
    );
  }
  if (norm.tooLong) {
    return jsonResponse(
      {
        error:
          "Choose a song that's 6 minutes or shorter, or use the free offline app.",
      },
      422,
    );
  }
  if (norm.tooShort) {
    return jsonResponse(
      { error: "This clip is too short to build a chart." },
      422,
    );
  }

  // Fetch stream via pinned Audius endpoint with safe HTTPS redirect validation
  let streamRes: Response;
  try {
    streamRes = await fetchWithSafeRedirects(
      norm.track.stream_url,
      fetchImpl,
      STREAM_TIMEOUT_MS,
      selfHost,
    );
  } catch {
    return jsonResponse(
      { error: "Could not stream this song from Audius. Please try again." },
      502,
    );
  }
  if (!streamRes.ok || !streamRes.body) {
    try {
      await streamRes.body?.cancel();
    } catch {
      // ignore
    }
    return jsonResponse(
      { error: "Could not stream this song from Audius. Please try again." },
      502,
    );
  }

  const streamContentType = (
    streamRes.headers.get("Content-Type") || "audio/mpeg"
  ).toLowerCase();
  if (
    !streamContentType.startsWith("audio/") &&
    !streamContentType.startsWith("application/octet-stream")
  ) {
    try {
      await streamRes.body.cancel();
    } catch {
      // ignore
    }
    return jsonResponse(
      { error: "This Audius stream format isn't supported." },
      422,
    );
  }

  let declaredContentLength: number | null = null;
  const streamLenHeader = streamRes.headers.get("Content-Length");
  if (streamLenHeader && DIGITS_ONLY_RE.test(streamLenHeader.trim())) {
    const parsedLen = Number.parseInt(streamLenHeader.trim(), 10);
    if (Number.isFinite(parsedLen) && parsedLen === 0) {
      try {
        await streamRes.body.cancel();
      } catch {
        // ignore
      }
      return jsonResponse(
        { error: "Could not stream this song from Audius. Please try again." },
        502,
      );
    }
    if (Number.isFinite(parsedLen) && parsedLen > MAX_AUDIO_BYTES) {
      try {
        await streamRes.body.cancel();
      } catch {
        // ignore
      }
      return jsonResponse(
        { error: "This song exceeds the 25 MB limit. Try a shorter track." },
        413,
      );
    }
    if (Number.isFinite(parsedLen) && parsedLen > 0) {
      declaredContentLength = parsedLen;
    }
  }

  let audioSha256: string | null = null;
  let bufferedAudio: Uint8Array<ArrayBuffer> | null = null;
  let passthroughStream: ReadableStream<Uint8Array> = streamRes.body;

  if (env.CHART_CACHE_KV) {
    try {
      const read = await readAudioForCacheLookup(
        streamRes.body,
        declaredContentLength,
      );
      if (read.kind === "buffered") {
        if (read.bytes.byteLength === 0) {
          return jsonResponse(
            { error: "Could not stream this song from Audius. Please try again." },
            502,
          );
        }
        bufferedAudio = read.bytes;
        audioSha256 = read.sha256;
      } else {
        passthroughStream = read.stream;
      }
    } catch (err) {
      if (err instanceof Error && err.message === "PAYLOAD_TOO_LARGE") {
        return jsonResponse(
          { error: "This song exceeds the 25 MB limit. Try a shorter track." },
          413,
        );
      }
      return jsonResponse(
        { error: "Could not read this song from Audius. Please try again." },
        502,
      );
    }

    if (audioSha256) {
      const shaCached = await lookupCachedChart(env, audioSha256);
      if (shaCached) {
        await runBackgroundOrAwait(
          ctx,
          putCachedAudiusChart(env, trackId, shaCached),
          "audius_chart_cache_alias_error",
        );
        const burst = checkReadBurstLimit(clientIp);
        if (!burst.allowed) {
          return jsonResponse(
            {
              error: "Too many requests. Please slow down.",
              retry_after_sec: burst.retryAfterSec,
            },
            429,
            { "Retry-After": String(burst.retryAfterSec) },
          );
        }
        return jsonResponse(
          {
            status: "completed",
            sm_text: personalizeCachedSm(shaCached.sm_text, norm.track.title),
            title: norm.track.title,
            bpm: shaCached.bpm,
            duration_sec: shaCached.duration_sec,
            preset_version: shaCached.preset_version,
            cached: true,
          },
          200,
          { "X-StepCOVNet-Cache": "HIT" },
        );
      }
    }
  }

  const quota = await checkAndIncrementIpQuota(env.RATE_LIMIT_KV, clientIp);
  if (!quota.allowed) {
    if (bufferedAudio === null) {
      try {
        await passthroughStream.cancel();
      } catch {
        // Ignore stream cancel error on quota rejection
      }
    }
    const errorMsg =
      quota.reason === "global_daily"
        ? "Today's free online generation capacity is full and resets at midnight UTC. Download the free offline app or use Google Colab for unlimited charts."
        : "Online generation quota reached. Download the free offline app or use Google Colab for unlimited charts.";
    return jsonResponse(
      {
        error: errorMsg,
        retry_after_sec: quota.retryAfterSec,
      },
      429,
      { "Retry-After": String(quota.retryAfterSec) },
    );
  }

  const safeTitle = sanitizeSmTagValue(norm.track.title);
  const safeFilename = `${safeTitle.replace(/[\\/:*?"<>|]+/g, "_").slice(0, 80) || "audius_track"}.mp3`;
  const targetUrl = `${modalIngressUrl}/jobs`;
  const upstreamHeaders = new Headers();
  upstreamHeaders.set("Authorization", `Bearer ${modalApiSecret}`);
  upstreamHeaders.set(
    "Content-Type",
    streamContentType.split(";")[0].trim() || "audio/mpeg",
  );
  upstreamHeaders.set("X-Audio-Filename", encodeURIComponent(safeFilename));
  upstreamHeaders.set("X-Song-Title", encodeURIComponent(safeTitle));

  let limitExceeded = false;
  const upstreamBody: BodyInit =
    bufferedAudio !== null
      ? bufferedAudio
      : createByteLimitedStream(passthroughStream, MAX_AUDIO_BYTES, () => {
          limitExceeded = true;
        });

  let upstreamRes: Response;
  try {
    upstreamRes = await fetchImpl(targetUrl, {
      method: "POST",
      headers: upstreamHeaders,
      body: upstreamBody,
      redirect: "manual",
      signal: AbortSignal.timeout(POST_UPSTREAM_TIMEOUT_MS),
      ...(bufferedAudio === null
        ? ({ duplex: "half" } as Record<string, unknown>)
        : {}),
    });
  } catch (err) {
    const errCause =
      err instanceof Error && "cause" in err
        ? (err as { cause?: unknown }).cause
        : null;
    if (
      limitExceeded ||
      (err instanceof Error && err.message === "PAYLOAD_TOO_LARGE") ||
      (errCause instanceof Error && errCause.message === "PAYLOAD_TOO_LARGE")
    ) {
      return jsonResponse(
        { error: "This song exceeds the 25 MB limit. Try a shorter track." },
        413,
      );
    }
    return jsonResponse(
      { error: "Generation service is temporarily unavailable." },
      502,
    );
  }

  const upstreamType = upstreamRes.headers.get("Content-Type") || "";
  if (upstreamType.includes("application/json")) {
    const payload = await upstreamRes.text();
    if (upstreamRes.ok && env.CHART_CACHE_KV) {
      try {
        const created = JSON.parse(payload) as { job_id?: unknown };
        if (
          typeof created.job_id === "string" &&
          SAFE_JOB_ID_RE.test(created.job_id)
        ) {
          await runBackgroundOrAwait(
            ctx,
            recordPendingJobMeta(env, created.job_id, {
              sha256: audioSha256 ?? undefined,
              audius_track_id: trackId,
            }),
            "audius_cache_meta_write_error",
          );
        }
      } catch {
        // Ignore non-parseable upstream JSON when recording cache metadata
      }
    }
    return new Response(payload, {
      status: upstreamRes.status,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        ...(env.CHART_CACHE_KV ? { "X-StepCOVNet-Cache": "MISS" } : {}),
      },
    });
  }

  try {
    await upstreamRes.body?.cancel();
  } catch {
    // Ignore body cancel errors on non-JSON upstream responses
  }
  return jsonResponse(
    {
      error:
        upstreamRes.status >= 500
          ? "Generation service returned an unexpected error."
          : "Could not start making your chart. Please try again.",
    },
    upstreamRes.ok ? 502 : upstreamRes.status,
  );
}
