import fs from "node:fs";
import path from "node:path";
import JSZip from "jszip";
import { describe, expect, it } from "vitest";
import {
  beatToTimeSec,
  parseSm,
  primaryBpm,
  quantizeBeat,
  timeSecToBeat,
} from "../src/components/chart/SmParser";
import {
  base64ToUint8Array,
  buildStepManiaZip,
  patchSmHeaders,
  sanitizeAudioFilename,
  sanitizeSongName,
} from "../src/components/chart/SmPackager";

const SAMPLE_SM = `#TITLE:Test Track;
#ARTIST:Demo;
#MUSIC:temp_upload_999.mp3;
#OFFSET:-0.050;
#BPMS:0.000=120.000,4.000=150.000;
#STOPS:4.000=0.500;

#NOTES:
     dance-single:
     StepCOVNet:
     Hard:
     10:
     0,0,0,0,0:
1000
0200
0001
0300
,
4001
0000
3000
0010
;
`;

describe("SmParser", () => {
  it("parses headers, BPM changes, stops, holds, rolls, and jumps", () => {
    const sim = parseSm(SAMPLE_SM);
    expect(sim.title).toBe("Test Track");
    expect(sim.offset).toBeCloseTo(-0.05, 5);
    expect(sim.bpms).toHaveLength(2);
    expect(sim.stops).toEqual([{ beat: 4, durationSec: 0.5 }]);
    expect(sim.charts).toHaveLength(1);

    const chart = sim.charts[0];
    expect(chart.difficulty).toBe("Hard");
    expect(chart.meter).toBe(10);
    // Row 0: tap L; Row 1: hold D (closed at row 3); Row 2: tap R; Row 4: roll L (closed at row 6) + tap R; Row 7: tap U
    expect(chart.notes).toHaveLength(6);

    const hold = chart.notes.find((n) => n.kind === "hold");
    expect(hold?.col).toBe(1);
    expect(hold?.beat).toBeCloseTo(1, 5);
    expect(hold?.endBeat).toBeCloseTo(3, 5);

    const roll = chart.notes.find((n) => n.kind === "roll");
    expect(roll?.col).toBe(0);
    expect(roll?.beat).toBeCloseTo(4, 5);
    expect(roll?.endBeat).toBeCloseTo(6, 5);
  });

  it("inverts beatToTimeSec and timeSecToBeat accurately across BPM changes, stops, and multiple beat<=0 entries", () => {
    const bpms = [
      { beat: -1, bpm: 100 },
      { beat: 0, bpm: 120 },
      { beat: 4, bpm: 160 },
    ];
    const stops = [{ beat: 4, durationSec: 0.25 }];
    for (const beat of [0, 1.5, 3.75, 4.5, 8.25]) {
      const t = beatToTimeSec(beat, -0.02, bpms, stops);
      const back = timeSecToBeat(t, -0.02, bpms, stops);
      expect(back).toBeCloseTo(beat, 3);
    }
  });

  it("classifies beat quantizations correctly", () => {
    expect(quantizeBeat(0)).toBe(4);
    expect(quantizeBeat(0.5)).toBe(8);
    expect(quantizeBeat(1 / 3)).toBe(12);
    expect(quantizeBeat(0.25)).toBe(16);
    expect(quantizeBeat(1 / 6)).toBe(24);
  });

  it("ignores invalid stops/BPMs, handles unsorted BPM arrays, and guards non-finite timing inputs", () => {
    const unsortedBpms = [
      { beat: 4, bpm: 160 },
      { beat: 0, bpm: 0 },
      { beat: 0, bpm: 120 },
      { beat: 8, bpm: -90 },
    ];
    const mixedStops = [
      { beat: -2, durationSec: 1.5 },
      { beat: 2, durationSec: -0.5 },
      { beat: 2, durationSec: 0 },
      { beat: 4, durationSec: 0.25 },
    ];
    for (const beat of [0, 2, 4.5, 9]) {
      const t = beatToTimeSec(beat, 0, unsortedBpms, mixedStops);
      const back = timeSecToBeat(t, 0, unsortedBpms, mixedStops);
      expect(back).toBeCloseTo(beat, 4);
    }
    expect(beatToTimeSec(Number.NaN, -0.05, unsortedBpms, mixedStops)).toBe(0.05);
    expect(beatToTimeSec(2, Number.NaN, unsortedBpms, mixedStops)).toBeCloseTo(1, 5);
    expect(timeSecToBeat(Number.NaN, -0.05, unsortedBpms, mixedStops)).toBe(0);
    expect(primaryBpm([{ beat: 0, bpm: 0 }, { beat: 4, bpm: 145 }])).toBe(145);
    expect(primaryBpm([{ beat: 0, bpm: -120 }, { beat: 4, bpm: Number.NaN }])).toBe(120);

    const parsed = parseSm(
      "#TITLE:Edge;\n#BPMS:0.000=0,4.000=-100;\n#STOPS:-1.000=0.5,2.000=-0.2,4.000=0.25;\n#NOTES:dance-single::Easy:1:0,0,0,0,0:1000\n0000\n0000\n0000\n;",
    );
    expect(parsed.bpms).toEqual([{ beat: 0, bpm: 120 }]);
    expect(parsed.stops).toEqual([{ beat: 4, durationSec: 0.25 }]);
  });

  it("parses all 3 bundled CC0 sample .sm files with all 5 difficulties and real generator artwork", () => {
    const samplesDir = path.resolve(process.cwd(), "public", "samples");
    const credits = JSON.parse(
      fs.readFileSync(path.join(samplesDir, "credits.json"), "utf-8"),
    ) as Array<{
      id: string;
      bpm: number;
      audioUrl: string;
      bannerUrl: string;
      backgroundUrl: string;
      jacketUrl: string;
    }>;
    expect(credits).toHaveLength(3);

    for (const item of credits) {
      const audioName = path.basename(item.audioUrl);
      const audioStat = fs.statSync(path.join(samplesDir, audioName));
      expect(audioStat.size).toBeGreaterThan(50_000);
      const bannerStat = fs.statSync(
        path.join(samplesDir, path.basename(item.bannerUrl)),
      );
      const bgStat = fs.statSync(
        path.join(samplesDir, path.basename(item.backgroundUrl)),
      );
      const jacketStat = fs.statSync(
        path.join(samplesDir, path.basename(item.jacketUrl)),
      );
      expect(bannerStat.size).toBeGreaterThan(10_000);
      expect(bgStat.size).toBeGreaterThan(50_000);
      expect(jacketStat.size).toBeGreaterThan(10_000);
      const raw = fs.readFileSync(path.join(samplesDir, `${item.id}.sm`), "utf-8");
      const parsed = parseSm(raw);
      expect(parsed.charts.map((c) => c.difficulty)).toEqual([
        "Beginner",
        "Easy",
        "Medium",
        "Hard",
        "Challenge",
      ]);
      expect(parsed.bpms[0].bpm).toBeCloseTo(item.bpm, 0);
      for (const ch of parsed.charts) {
        expect(ch.notes.length).toBeGreaterThan(10);
      }
    }
  });
});

describe("SmPackager", () => {
  it("sanitizes unsafe path characters, control characters, and audio extensions", () => {
    expect(sanitizeSongName('My:Song/With*Chars?')).toBe("My_Song_With_Chars_");
    expect(sanitizeSongName("Bad\x00/\x1fName\x07Here")).toBe("Bad_Name_Here");
    expect(sanitizeAudioFilename("track.MP3", "My Song")).toBe("My Song.mp3");
    expect(sanitizeAudioFilename("track.exe", "My Song")).toBe("My Song.ogg");
  });

  it("patches #MUSIC, #JACKET, #BANNER, and #BACKGROUND safely even with $-patterns and semicolons", () => {
    expect(sanitizeSongName("Ke$ha;Part2")).toBe("Ke$ha_Part2");
    const patched = patchSmHeaders(SAMPLE_SM, {
      title: "Ke$ha $& $' $1;Remix",
      musicFilename: "Ke$ha_Part2.mp3",
      jacketFilename: "jacket.png",
      bannerFilename: "banner.png",
      backgroundFilename: "bg.png",
    });
    expect(patched).toContain("#TITLE:Ke$ha $& $' $1 Remix;");
    expect(patched).toContain("#MUSIC:Ke$ha_Part2.mp3;");
    expect(patched).toContain("#JACKET:jacket.png;");
    expect(patched).toContain("#BANNER:banner.png;");
    expect(patched).toContain("#BACKGROUND:bg.png;");
    expect(patched).not.toContain("temp_upload_999.mp3");
  });

  it("builds a valid StepMania ZIP folder with generator .sm, audio, banner, background, and optional jacket", async () => {
    const fakeAudio = new Uint8Array([0x4f, 0x67, 0x67, 0x53, 0x00, 0x02]);
    const fakeJacket = base64ToUint8Array("iVBORw0=");
    const fakeBanner = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x02]);
    const fakeBg = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x03]);
    const { zipBlob, zipFilename, folderName } = await buildStepManiaZip({
      title: "Midnight:Drive",
      smText: SAMPLE_SM,
      audioData: fakeAudio,
      audioFilename: "upload.mp3",
      jacketData: fakeJacket,
      jacketFilename: "jacket.jpg",
      bannerData: fakeBanner,
      backgroundData: fakeBg,
    });

    expect(folderName).toBe("Midnight_Drive");
    expect(zipFilename).toBe("Midnight_Drive.zip");

    const archive = await JSZip.loadAsync(await zipBlob.arrayBuffer());
    const smEntry = archive.file("Midnight_Drive/Midnight_Drive.sm");
    const audioEntry = archive.file("Midnight_Drive/Midnight_Drive.mp3");
    const jacketEntry = archive.file("Midnight_Drive/jacket.jpg");
    const bannerEntry = archive.file("Midnight_Drive/banner.png");
    const bgEntry = archive.file("Midnight_Drive/bg.png");

    expect(smEntry).not.toBeNull();
    expect(audioEntry).not.toBeNull();
    expect(jacketEntry).not.toBeNull();
    expect(bannerEntry).not.toBeNull();
    expect(bgEntry).not.toBeNull();

    const smOut = await smEntry!.async("string");
    expect(smOut).toContain("#MUSIC:Midnight_Drive.mp3;");
    expect(smOut).toContain("#JACKET:jacket.jpg;");
    expect(smOut).toContain("#BANNER:banner.png;");
    expect(smOut).toContain("#BACKGROUND:bg.png;");
    const audioOut = await audioEntry!.async("uint8array");
    expect(Array.from(audioOut)).toEqual(Array.from(fakeAudio));
  });

  it("wires jacketUrl into ChartPreviewer ZIP export for samples and desktop charts", () => {
    const webRoot = process.cwd();
    const previewerSrc = fs.readFileSync(
      path.join(webRoot, "src", "components", "chart", "ChartPreviewer.tsx"),
      "utf-8",
    );
    const studioWidgetSrc = fs.readFileSync(
      path.join(webRoot, "src", "components", "StudioWidget.tsx"),
      "utf-8",
    );
    const desktopStudioSrc = fs.readFileSync(
      path.join(webRoot, "desktop", "components", "StudioView.tsx"),
      "utf-8",
    );
    expect(previewerSrc).toContain("fetchOptionalBlob(jacketUrl)");
    expect(studioWidgetSrc).toContain(
      "jacketUrl={activeUploaded ? undefined : activeSample.jacketUrl}",
    );
    expect(desktopStudioSrc).toContain("jacketUrl={");
    expect(desktopStudioSrc).toContain("activeChart.cover_url");
  });
});
