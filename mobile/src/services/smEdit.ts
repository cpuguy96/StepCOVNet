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

/**
 * Reads a header tag value (e.g. "TITLE", "ARTIST") from an .sm file.
 */
export function parseSmTag(smText: string, tagName: string): string {
  const { header } = splitHeaderAndBody(smText);
  const target = tagName.toUpperCase();
  const len = header.length;
  let pos = 0;
  let colonIdx = -1;

  while (pos < len) {
    const hashIdx = header.indexOf("#", pos);
    if (hashIdx < 0) return "";
    if (colonIdx <= hashIdx) {
      colonIdx = header.indexOf(":", hashIdx + 1);
      if (colonIdx < 0) return "";
    }
    const nextHashIdx = header.indexOf("#", hashIdx + 1);
    if (nextHashIdx >= 0 && nextHashIdx < colonIdx) {
      pos = nextHashIdx;
      continue;
    }
    if (header.slice(hashIdx + 1, colonIdx).toUpperCase() === target) {
      const semiIdx = header.indexOf(";", colonIdx + 1);
      if (semiIdx < 0) return "";
      return header.slice(colonIdx + 1, semiIdx).trim();
    }
    pos = colonIdx + 1;
  }
  return "";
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

function editableTagPattern(tagName: EditableSmTag): RegExp {
  switch (tagName) {
    case "TITLE":
      return /#TITLE:[^;]*;/i;
    case "ARTIST":
      return /#ARTIST:[^;]*;/i;
    case "OFFSET":
      return /#OFFSET:[^;]*;/i;
  }
}

function upsertHeaderTag(
  header: string,
  tagName: EditableSmTag,
  value: string,
  eol: string,
): string {
  const re = editableTagPattern(tagName);
  const replacement = `#${tagName}:${value};`;
  if (re.test(header)) {
    return header.replace(re, () => replacement);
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
