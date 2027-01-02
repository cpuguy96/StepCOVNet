/**
 * Pure StepMania (.sm) metadata & sync offset editing utilities.
 * Safely modifies header tags (#TITLE, #ARTIST, #OFFSET) without touching
 * #BPMS, #STOPS, #NOTES, or other simfile sections.
 */

export interface SmMetadataPatch {
  title?: string;
  artist?: string;
  offsetSec?: number;
}

/**
 * Strips semicolons and line breaks so user input cannot corrupt .sm tag delimiters.
 */
export function sanitizeSmTagValue(value: string): string {
  return value
    .replace(/[\r\n;]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function splitHeaderAndBody(smText: string): { header: string; body: string } {
  const match = smText.match(/(^|[\r\n])#NOTES\s*:/i);
  if (!match || match.index === undefined) {
    return { header: smText, body: "" };
  }
  const splitIdx = match.index + (match[1] ? match[1].length : 0);
  return {
    header: smText.slice(0, splitIdx),
    body: smText.slice(splitIdx),
  };
}

function formatOffsetSec(offsetSec: number): string {
  const safe = Number.isFinite(offsetSec) ? offsetSec : 0;
  const normalized = Object.is(safe, -0) || Math.abs(safe) < 0.0005 ? 0 : safe;
  return normalized.toFixed(3);
}

interface HeaderTagSpan {
  tagStart: number;
  valueStart: number;
  valueEnd: number;
  semiEnd: number;
}

function findHeaderTagEnd(header: string, valueStart: number): number {
  const len = header.length;
  let pos = valueStart;
  while (pos < len) {
    const ch = header[pos];
    if (ch === ";") {
      return pos;
    }
    if (ch === "\n" || ch === "\r") {
      let next = pos + 1;
      while (next < len && (header[next] === " " || header[next] === "\t")) {
        next += 1;
      }
      if (next < len && header[next] === "#") {
        let j = next + 1;
        while (
          j < len &&
          header[j] !== ":" &&
          header[j] !== ";" &&
          header[j] !== "#" &&
          header[j] !== "\n" &&
          header[j] !== "\r"
        ) {
          j += 1;
        }
        if (j < len && header[j] === ":") {
          // Preceding tag was unclosed and a new line-start `#TAG:` began
          return -1;
        }
      }
    }
    pos += 1;
  }
  return -1;
}

function findHeaderTagSpan(
  header: string,
  targetUpper: string,
): HeaderTagSpan | null {
  const len = header.length;
  let pos = 0;
  let atTagBoundary = true;

  while (pos < len) {
    const ch = header[pos];
    if (ch === "\n" || ch === "\r" || ch === ";") {
      atTagBoundary = true;
      pos += 1;
      continue;
    }
    if (atTagBoundary) {
      if (ch === " " || ch === "\t") {
        pos += 1;
        continue;
      }
      if (ch === "/" && pos + 1 < len && header[pos + 1] === "/") {
        const nl = header.indexOf("\n", pos + 2);
        if (nl < 0) return null;
        pos = nl + 1;
        atTagBoundary = true;
        continue;
      }
      if (ch === "#") {
        let i = pos + 1;
        while (
          i < len &&
          header[i] !== ":" &&
          header[i] !== ";" &&
          header[i] !== "#" &&
          header[i] !== "\n" &&
          header[i] !== "\r"
        ) {
          i += 1;
        }
        if (i < len && header[i] === ":") {
          const name = header.slice(pos + 1, i).trim().toUpperCase();
          if (name === targetUpper) {
            const semiIdx = findHeaderTagEnd(header, i + 1);
            if (semiIdx < 0) return null;
            return {
              tagStart: pos,
              valueStart: i + 1,
              valueEnd: semiIdx,
              semiEnd: semiIdx + 1,
            };
          }
          pos = i + 1;
          atTagBoundary = false;
          continue;
        }
        atTagBoundary = false;
        pos = i > pos + 1 ? i : pos + 1;
        continue;
      }
      atTagBoundary = false;
    }
    pos += 1;
  }
  return null;
}

/**
 * Reads a header tag value (e.g. "TITLE", "ARTIST") from an .sm file.
 */
export function parseSmTag(smText: string, tagName: string): string {
  const { header } = splitHeaderAndBody(smText);
  const span = findHeaderTagSpan(header, tagName.trim().toUpperCase());
  return span ? header.slice(span.valueStart, span.valueEnd).trim() : "";
}

/**
 * Reads `#OFFSET:...;` from an .sm file header, defaulting to 0 seconds.
 */
export function parseSmOffsetSec(smText: string): number {
  const raw = parseSmTag(smText, "OFFSET");
  if (!raw) return 0;
  const parsed = Number.parseFloat(raw);
  if (!Number.isFinite(parsed)) return 0;
  return Object.is(parsed, -0) ? 0 : parsed;
}

type EditableSmTag = "TITLE" | "ARTIST" | "OFFSET";

function upsertHeaderTag(
  header: string,
  tagName: EditableSmTag,
  value: string,
  eol: string,
): string {
  const replacement = `#${tagName}:${value};`;
  const span = findHeaderTagSpan(header, tagName);
  if (span) {
    return `${header.slice(0, span.tagStart)}${replacement}${header.slice(span.semiEnd)}`;
  }
  if (header.length === 0) {
    return `${replacement}${eol}`;
  }
  const endsWithNewline = /\r?\n$/.test(header);
  return `${header}${endsWithNewline ? "" : eol}${replacement}${eol}`;
}

/**
 * Safely updates or inserts `#TITLE`, `#ARTIST`, and `#OFFSET` (3-decimal precision)
 * in the simfile header while preserving `#BPMS`, `#NOTES`, and all other tags.
 */
export function updateSmMetadata(
  smText: string,
  patch: SmMetadataPatch,
): string {
  const eol = smText.includes("\r\n") ? "\r\n" : "\n";
  const { header, body } = splitHeaderAndBody(smText);
  let nextHeader = header;

  if (patch.title !== undefined) {
    nextHeader = upsertHeaderTag(
      nextHeader,
      "TITLE",
      sanitizeSmTagValue(patch.title),
      eol,
    );
  }

  if (patch.artist !== undefined) {
    nextHeader = upsertHeaderTag(
      nextHeader,
      "ARTIST",
      sanitizeSmTagValue(patch.artist),
      eol,
    );
  }

  if (patch.offsetSec !== undefined) {
    nextHeader = upsertHeaderTag(
      nextHeader,
      "OFFSET",
      formatOffsetSec(patch.offsetSec),
      eol,
    );
  }

  return `${nextHeader}${body}`;
}

/**
 * Adjusts `#OFFSET` in an .sm file by a delta in milliseconds.
 */
export function applySmOffsetDeltaMs(smText: string, deltaMs: number): string {
  if (!Number.isFinite(deltaMs) || deltaMs === 0) {
    return smText;
  }
  const currentSec = parseSmOffsetSec(smText);
  const nextSec = currentSec + deltaMs / 1000;
  return updateSmMetadata(smText, { offsetSec: nextSec });
}
