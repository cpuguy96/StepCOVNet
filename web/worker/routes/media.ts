import type { WorkerEnv } from "../index";

interface ByteRange {
  start: number;
  end: number;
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

  if (totalSize <= 0) return "unsatisfiable";

  if (startRaw === "") {
    const suffixLen = Number.parseInt(endRaw, 10);
    if (!Number.isFinite(suffixLen) || suffixLen <= 0) return "unsatisfiable";
    const start = Math.max(0, totalSize - suffixLen);
    return { start, end: totalSize - 1 };
  }

  const start = Number.parseInt(startRaw, 10);
  if (!Number.isFinite(start) || start < 0 || start >= totalSize) {
    return "unsatisfiable";
  }

  if (endRaw === "") {
    return { start, end: totalSize - 1 };
  }

  const parsedEnd = Number.parseInt(endRaw, 10);
  if (!Number.isFinite(parsedEnd) || parsedEnd < start) {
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
      await assetRes.body?.cancel();
      return new Response(null, {
        status: assetRes.status,
        headers: assetRes.headers,
      });
    }
    return assetRes;
  }

  const bytes = new Uint8Array(await assetRes.arrayBuffer());
  const totalSize = bytes.byteLength;

  const baseHeaders = new Headers(assetRes.headers);
  if (!baseHeaders.has("Content-Type")) {
    baseHeaders.set("Content-Type", "audio/mpeg");
  }
  baseHeaders.set("Accept-Ranges", "bytes");
  if (!baseHeaders.has("Cache-Control")) {
    baseHeaders.set("Cache-Control", "public, max-age=604800");
  }
  baseHeaders.delete("Content-Encoding");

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
    return new Response(method === "HEAD" ? null : bytes.subarray(start, end + 1), {
      status: 206,
      headers: baseHeaders,
    });
  }

  baseHeaders.set("Content-Length", String(totalSize));
  return new Response(method === "HEAD" ? null : bytes, {
    status: 200,
    headers: baseHeaders,
  });
}
