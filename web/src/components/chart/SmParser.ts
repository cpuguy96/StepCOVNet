/**
 * Pure TypeScript parser for StepMania `.sm` charts.
 * Supports `#TITLE`, `#ARTIST`, `#MUSIC`, `#OFFSET`, `#BPMS`, `#STOPS`,
 * and 4-panel `dance-single` `#NOTES` blocks (taps, jumps, holds, rolls, mines).
 */

export type DifficultyName =
  | "Beginner"
  | "Easy"
  | "Medium"
  | "Hard"
  | "Challenge";

export type NoteKind = "tap" | "hold" | "roll" | "mine";

export type Quantization = 4 | 8 | 12 | 16 | 24 | 32 | 48;

export interface BpmSegment {
  beat: number;
  bpm: number;
}

export interface StopSegment {
  beat: number;
  durationSec: number;
}

export interface ParsedNote {
  beat: number;
  timeSec: number;
  col: 0 | 1 | 2 | 3;
  kind: NoteKind;
  quant: Quantization;
  endBeat?: number;
  endTimeSec?: number;
}

export interface ParsedChart {
  stepType: string;
  description: string;
  difficulty: DifficultyName;
  meter: number;
  notes: ParsedNote[];
  stepRows: number;
  durationSec: number;
}

export interface ParsedSimfile {
  title: string;
  artist: string;
  music: string;
  offset: number;
  bpms: BpmSegment[];
  stops: StopSegment[];
  charts: ParsedChart[];
}

const DIFFICULTY_ORDER: readonly DifficultyName[] = [
  "Beginner",
  "Easy",
  "Medium",
  "Hard",
  "Challenge",
];

function stripComments(raw: string): string {
  return raw.replace(/\/\/[^\r\n]*/g, "");
}

type ParsedSmHeaderTag =
  | "TITLE"
  | "ARTIST"
  | "MUSIC"
  | "OFFSET"
  | "BPMS"
  | "STOPS";

function readTagPattern(tag: ParsedSmHeaderTag): RegExp {
  switch (tag) {
    case "TITLE":
      return /#TITLE:([\s\S]*?);/i;
    case "ARTIST":
      return /#ARTIST:([\s\S]*?);/i;
    case "MUSIC":
      return /#MUSIC:([\s\S]*?);/i;
    case "OFFSET":
      return /#OFFSET:([\s\S]*?);/i;
    case "BPMS":
      return /#BPMS:([\s\S]*?);/i;
    case "STOPS":
      return /#STOPS:([\s\S]*?);/i;
  }
}

function readTag(text: string, tag: ParsedSmHeaderTag): string {
  const match = text.match(readTagPattern(tag));
  return match ? match[1].trim() : "";
}

function parsePairs(raw: string): Array<[number, number]> {
  if (!raw.trim()) return [];
  const pairs: Array<[number, number]> = [];
  for (const entry of raw.split(",")) {
    const trimmed = entry.trim();
    if (!trimmed) continue;
    const eq = trimmed.indexOf("=");
    if (eq < 0) continue;
    const left = Number.parseFloat(trimmed.slice(0, eq).trim());
    const right = Number.parseFloat(trimmed.slice(eq + 1).trim());
    if (Number.isFinite(left) && Number.isFinite(right)) {
      pairs.push([left, right]);
    }
  }
  pairs.sort((a, b) => a[0] - b[0]);
  return pairs;
}

export function normalizeDifficulty(raw: string): DifficultyName {
  const low = raw.trim().toLowerCase();
  if (low === "beginner" || low === "novice") return "Beginner";
  if (low === "easy" || low === "basic") return "Easy";
  if (low === "medium" || low === "another" || low === "trick") return "Medium";
  if (low === "hard" || low === "maniac" || low === "ssr") return "Hard";
  return "Challenge";
}

export function quantizeBeat(beat: number): Quantization {
  const frac = ((beat % 1) + 1) % 1;
  const eps = 1e-3;
  const isMultiple = (denom: number): boolean => {
    const scaled = frac * denom;
    return Math.abs(scaled - Math.round(scaled)) < eps * denom;
  };
  if (isMultiple(1)) return 4;
  if (isMultiple(2)) return 8;
  if (isMultiple(3)) return 12;
  if (isMultiple(4)) return 16;
  if (isMultiple(6)) return 24;
  if (isMultiple(8)) return 32;
  return 48;
}

function normalizePositiveBpms(
  bpms: readonly BpmSegment[],
): readonly BpmSegment[] {
  if (bpms.length === 0) return [{ beat: 0, bpm: 120 }];
  let allValidAndSorted = true;
  let prevBeat = -Infinity;
  for (let i = 0; i < bpms.length; i++) {
    const seg = bpms[i];
    if (
      !Number.isFinite(seg.beat) ||
      !Number.isFinite(seg.bpm) ||
      seg.bpm <= 0 ||
      seg.beat < prevBeat
    ) {
      allValidAndSorted = false;
      break;
    }
    prevBeat = seg.beat;
  }
  if (allValidAndSorted) return bpms;
  const valid = bpms
    .filter(
      (seg) =>
        Number.isFinite(seg.beat) && Number.isFinite(seg.bpm) && seg.bpm > 0,
    )
    .sort((a, b) => a.beat - b.beat);
  return valid.length > 0 ? valid : [{ beat: 0, bpm: 120 }];
}

/**
 * Convert a musical beat position to audio playback time in seconds,
 * accounting for `#OFFSET`, `#BPMS` changes, and `#STOPS`.
 */
export function beatToTimeSec(
  beat: number,
  offset: number,
  bpms: readonly BpmSegment[],
  stops: readonly StopSegment[],
): number {
  const safeOffset = Number.isFinite(offset) ? offset : 0;
  if (!Number.isFinite(beat)) return -safeOffset;
  const segments = normalizePositiveBpms(bpms);
  let timeSec = -safeOffset;
  let curBeat = 0;
  let curBpm = segments[0].bpm;
  for (const seg of segments) {
    if (seg.beat <= 0) {
      curBpm = seg.bpm;
    }
  }

  if (beat < 0) {
    return timeSec + (beat * 60) / curBpm;
  }

  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    if (seg.beat <= 0) {
      curBpm = seg.bpm;
      continue;
    }
    if (seg.beat >= beat) break;
    timeSec += ((seg.beat - curBeat) * 60) / curBpm;
    curBeat = seg.beat;
    curBpm = seg.bpm;
  }

  timeSec += ((beat - curBeat) * 60) / curBpm;

  for (const stop of stops) {
    if (
      Number.isFinite(stop.beat) &&
      Number.isFinite(stop.durationSec) &&
      stop.beat >= 0 &&
      stop.durationSec > 0 &&
      stop.beat < beat - 1e-6
    ) {
      timeSec += stop.durationSec;
    }
  }
  return timeSec;
}

/**
 * Convert audio playback time in seconds back into musical beat position.
 */
export function timeSecToBeat(
  timeSec: number,
  offset: number,
  bpms: readonly BpmSegment[],
  stops: readonly StopSegment[],
): number {
  if (!Number.isFinite(timeSec)) return 0;
  const safeOffset = Number.isFinite(offset) ? offset : 0;
  const segments = normalizePositiveBpms(bpms);
  const sortedStops = stops
    .filter(
      (st) =>
        Number.isFinite(st.beat) &&
        Number.isFinite(st.durationSec) &&
        st.beat >= 0 &&
        st.durationSec > 0,
    )
    .sort((a, b) => a.beat - b.beat);
  let elapsed = -safeOffset;
  let curBeat = 0;
  let curBpm = segments[0].bpm;
  for (const seg of segments) {
    if (seg.beat <= 0) {
      curBpm = seg.bpm;
    }
  }

  if (timeSec <= elapsed) {
    return ((timeSec - elapsed) * curBpm) / 60;
  }

  // Merge BPM change and stop events in beat order
  const events: Array<
    | { beat: number; type: "bpm"; value: number }
    | { beat: number; type: "stop"; value: number }
  > = [];
  for (const seg of segments) {
    if (seg.beat > 0) {
      events.push({ beat: seg.beat, type: "bpm", value: seg.bpm });
    }
  }
  for (const st of sortedStops) {
    events.push({ beat: st.beat, type: "stop", value: st.durationSec });
  }
  events.sort((a, b) =>
    a.beat !== b.beat ? a.beat - b.beat : a.type === "stop" ? -1 : 1,
  );

  for (const ev of events) {
    const dtToEvent = ((ev.beat - curBeat) * 60) / curBpm;
    if (elapsed + dtToEvent >= timeSec) {
      return curBeat + ((timeSec - elapsed) * curBpm) / 60;
    }
    elapsed += dtToEvent;
    curBeat = ev.beat;
    if (ev.type === "stop") {
      if (elapsed + ev.value >= timeSec) {
        return curBeat;
      }
      elapsed += ev.value;
    } else {
      curBpm = ev.value;
    }
  }

  return curBeat + ((timeSec - elapsed) * curBpm) / 60;
}

export function parseSm(smText: string): ParsedSimfile {
  const clean = stripComments(smText);
  const title = readTag(clean, "TITLE") || "Untitled Song";
  const artist = readTag(clean, "ARTIST") || "";
  const music = readTag(clean, "MUSIC") || "";
  const rawOffset = Number.parseFloat(readTag(clean, "OFFSET"));
  const offset = Number.isFinite(rawOffset) ? rawOffset : 0;

  const bpmPairs = parsePairs(readTag(clean, "BPMS")).filter(
    ([, bpm]) => bpm > 0,
  );
  const bpms: BpmSegment[] =
    bpmPairs.length > 0
      ? bpmPairs.map(([beat, bpm]) => ({ beat, bpm }))
      : [{ beat: 0, bpm: 120 }];

  const stops: StopSegment[] = parsePairs(readTag(clean, "STOPS"))
    .filter(([beat, durationSec]) => beat >= 0 && durationSec > 0)
    .map(([beat, durationSec]) => ({ beat, durationSec }));

  const charts: ParsedChart[] = [];
  const notesRe = /#NOTES:([\s\S]*?);/gi;
  let match: RegExpExecArray | null;

  while ((match = notesRe.exec(clean)) !== null) {
    const block = match[1];
    const parts = block.split(":");
    if (parts.length < 6) continue;

    const stepType = parts[0].trim();
    if (stepType.toLowerCase() !== "dance-single") continue;

    const description = parts[1].trim();
    const difficulty = normalizeDifficulty(parts[2]);
    const rawMeter = Number.parseInt(parts[3].trim(), 10);
    const meter = Number.isFinite(rawMeter) && rawMeter > 0 ? rawMeter : 1;
    const noteData = parts.slice(5).join(":").trim();

    const measures = noteData.split(",");
    const notes: ParsedNote[] = [];
    const activeHolds: Array<ParsedNote | null> = [null, null, null, null];
    let stepRows = 0;
    let maxTimeSec = 0;

    for (let mIdx = 0; mIdx < measures.length; mIdx++) {
      const rows = measures[mIdx]
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter((line) => line.length >= 4 && /^[0-4MKL]+$/i.test(line));
      if (rows.length === 0) continue;

      for (let rIdx = 0; rIdx < rows.length; rIdx++) {
        const row = rows[rIdx];
        const beat = mIdx * 4 + (rIdx * 4) / rows.length;
        const timeSec = beatToTimeSec(beat, offset, bpms, stops);
        const quant = quantizeBeat(beat);
        let rowHasStep = false;

        for (let col = 0; col < 4; col++) {
          const ch = row[col].toUpperCase();
          const c = col as 0 | 1 | 2 | 3;
          if (ch === "1") {
            notes.push({ beat, timeSec, col: c, kind: "tap", quant });
            rowHasStep = true;
            if (timeSec > maxTimeSec) maxTimeSec = timeSec;
          } else if (ch === "2" || ch === "4") {
            const note: ParsedNote = {
              beat,
              timeSec,
              col: c,
              kind: ch === "2" ? "hold" : "roll",
              quant,
            };
            notes.push(note);
            activeHolds[col] = note;
            rowHasStep = true;
            if (timeSec > maxTimeSec) maxTimeSec = timeSec;
          } else if (ch === "3") {
            const open = activeHolds[col];
            if (open) {
              open.endBeat = beat;
              open.endTimeSec = timeSec;
              activeHolds[col] = null;
            }
            if (timeSec > maxTimeSec) maxTimeSec = timeSec;
          } else if (ch === "M") {
            notes.push({ beat, timeSec, col: c, kind: "mine", quant });
          }
        }
        if (rowHasStep) stepRows += 1;
      }
    }

    charts.push({
      stepType,
      description,
      difficulty,
      meter,
      notes,
      stepRows,
      durationSec: maxTimeSec,
    });
  }

  charts.sort(
    (a, b) =>
      DIFFICULTY_ORDER.indexOf(a.difficulty) -
      DIFFICULTY_ORDER.indexOf(b.difficulty),
  );

  return { title, artist, music, offset, bpms, stops, charts };
}

export function primaryBpm(bpms: readonly BpmSegment[]): number {
  const valid = bpms.find((seg) => Number.isFinite(seg.bpm) && seg.bpm > 0);
  return valid ? valid.bpm : 120;
}
