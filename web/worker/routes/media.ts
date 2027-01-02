import type { WorkerEnv } from "../index";

interface ByteRange {
  start: number;
  end: number;
}

function parseCappedNonNegativeInt(raw: string, capExclusive: number): number {
  const stripped = raw.replace(/^0+/, "");
  if (stripped === "") return 0;
  if (stripped.length > 16) return capExclusive;
  const parsed = Number(stripped);
  if (!Number.isFinite(parsed) || parsed >= capExclusive) return capExclusive;
  return parsed;
}

function parseExactContentLength(raw: string | null): number | null {
  if (raw === null) return null;
  const trimmed = raw.trim();
  if (!/^\d+$/.test(trimmed)) return null;
  const parsed = Number(trimmed);
  return Number.isSafeInteger(parsed) && parsed >= 0 ? parsed : null;
}

/**
 * Parse a single RFC 9110 byte-range-spec (`bytes=start-end`, `bytes=start-`,
 * or `bytes=-suffix`) against a known `totalSize`.
 * Returns `"unsatisfiable"` if the header is present and syntactically valid
 * (or out of bounds) but cannot be satisfied, or `null` if no single range
 * header applies (falls back to full 200 response).
 */
export function parseByteRange(
  rangeHeader: string | null,
  totalSize: number,
): ByteRange | "unsatisfiable" | null {
  if (!rangeHeader) return null;
  const trimmed = rangeHeader.trim();
  if (!/^bytes=/i.test(trimmed)) return null;
  const spec = trimmed.slice(6).trim();
  // Multi-range requests (comma-separated) fall back to 200 per browser <audio> usage
  if (!spec || spec.includes(",")) return null;

  const dashIdx = spec.indexOf("-");
  if (dashIdx === -1) return null;
  const startRaw = spec.slice(0, dashIdx).trim();
  const endRaw = spec.slice(dashIdx + 1).trim();

  // RFC 9110 §14.2: syntactically invalid byte-range specs are ignored (serve 200)
  if (startRaw === "" && endRaw === "") return null;
  if (startRaw !== "" && !/^\d+$/.test(startRaw)) return null;
  if (endRaw !== "" && !/^\d+$/.test(endRaw)) return null;

  if (!Number.isSafeInteger(totalSize) || totalSize <= 0) {
    return "unsatisfiable";
  }

  if (startRaw === "") {
    const suffixLen = parseCappedNonNegativeInt(endRaw, totalSize);
    if (suffixLen <= 0) return "unsatisfiable";
    const start = Math.max(0, totalSize - suffixLen);
    return { start, end: totalSize - 1 };
  }

  const start = parseCappedNonNegativeInt(startRaw, totalSize);
  if (start >= totalSize) {
    return "unsatisfiable";
  }

  if (endRaw === "") {
    return { start, end: totalSize - 1 };
  }

  const parsedEnd = parseCappedNonNegativeInt(endRaw, totalSize);
  if (parsedEnd < start) {
    return "unsatisfiable";
  }

  return { start, end: Math.min(parsedEnd, totalSize - 1) };
}

/**
 * Serve `/samples/*.mp3` from Cloudflare Workers Static Assets with full
 * RFC 9110 `Accept-Ranges: bytes` + `206 Partial Content` support so Chrome,
 * Safari, and iOS `<audio>` elements can seek and drag the timeline cleanly.
 */
export async function handleSampleMedia(
  request: Request,
  env: WorkerEnv,
): Promise<Response> {
  const method = request.method.toUpperCase();
  if (method !== "GET" && method !== "HEAD") {
    return new Response("Method Not Allowed", {
      status: 405,
      headers: { Allow: "GET, HEAD" },
    });
  }

  // Fetch the complete underlying static asset cleanly without Range so Workers
  // Static Assets always supplies full bytes + ETag/Content-Type.
  const assetUrl = new URL(request.url);
  const assetReq = new Request(assetUrl.toString(), { method: "GET" });
  const assetRes = await env.ASSETS.fetch(assetReq);
  if (!assetRes.ok) {
    if (method === "HEAD") {
      await assetRes.body?.cancel().catch(() => {});
      return new Response(null, {
        status: assetRes.status,
        headers: assetRes.headers,
      });
    }
    return assetRes;
  }

  const baseHeaders = new Headers(assetRes.headers);
  if (!baseHeaders.has("Content-Type")) {
    baseHeaders.set("Content-Type", "audio/mpeg");
  }
  baseHeaders.set("Accept-Ranges", "bytes");
  if (!baseHeaders.has("Cache-Control")) {
    baseHeaders.set("Cache-Control", "public, max-age=604800");
  }
  const hasContentEncoding = Boolean(assetRes.headers.get("Content-Encoding"));
  baseHeaders.delete("Content-Encoding");

  let bytes: Uint8Array<ArrayBuffer> | null = null;
  let totalSize: number;
  const knownUncompressedLength =
    method === "HEAD" && !hasContentEncoding
      ? parseExactContentLength(assetRes.headers.get("Content-Length"))
      : null;

  if (knownUncompressedLength !== null) {
    await assetRes.body?.cancel().catch(() => {});
    totalSize = knownUncompressedLength;
  } else {
    bytes = new Uint8Array(await assetRes.arrayBuffer());
    totalSize = bytes.byteLength;
  }

  const rangeHeader = request.headers.get("Range");
  const parsedRange = parseByteRange(rangeHeader, totalSize);

  if (parsedRange === "unsatisfiable") {
    baseHeaders.set("Content-Range", `bytes */${totalSize}`);
    baseHeaders.set("Content-Length", "0");
    return new Response(null, { status: 416, headers: baseHeaders });
  }

  if (parsedRange !== null) {
    const { start, end } = parsedRange;
    const chunkLength = end - start + 1;
    baseHeaders.set("Content-Range", `bytes ${start}-${end}/${totalSize}`);
    baseHeaders.set("Content-Length", String(chunkLength));
    return new Response(
      method === "HEAD" || bytes === null
        ? null
        : bytes.subarray(start, end + 1),
      {
        status: 206,
        headers: baseHeaders,
      },
    );
  }

  baseHeaders.set("Content-Length", String(totalSize));
  return new Response(method === "HEAD" ? null : bytes, {
    status: 200,
    headers: baseHeaders,
  });
}
