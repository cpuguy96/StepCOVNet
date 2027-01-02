import { describe, expect, it } from "vitest";
import {
  applySmOffsetDeltaMs,
  parseSmOffsetSec,
  parseSmTag,
  sanitizeSmTagValue,
  updateSmMetadata,
} from "../src/services/smEdit";

const BASE_SM = `#TITLE:Original Title;
#SUBTITLE:;
#ARTIST:Original Artist;
#MUSIC:track.mp3;
#OFFSET:-0.125;
#BPMS:0.000=140.000,64.000=150.000;
#STOPS:;
#NOTES:
     dance-single:
     :
     Hard:
     8:
     0,0,0,0,0:
1000
0100
0010
0001
;
`;

describe("smEdit", () => {
  it("parses #OFFSET and other header tags accurately", () => {
    expect(parseSmOffsetSec(BASE_SM)).toBe(-0.125);
    expect(parseSmOffsetSec("#TITLE:No Offset;\n#NOTES:;")).toBe(0);
    expect(parseSmOffsetSec("#OFFSET:not-a-number;")).toBe(0);
    expect(parseSmOffsetSec("#OFFSET:-0.000;")).toBe(0);
    expect(parseSmTag(BASE_SM, "TITLE")).toBe("Original Title");
    expect(parseSmTag(BASE_SM, "title")).toBe("Original Title");
    expect(parseSmTag(BASE_SM, "ARTIST")).toBe("Original Artist");
    expect(parseSmTag(BASE_SM, "MISSING")).toBe("");
    expect(parseSmTag("#SUBTITLE:Sub;\n#TITLE:Main;", "TITLE")).toBe("Main");
    expect(parseSmTag("#TITLE:Unclosed", "TITLE")).toBe("");
    // Unicode case-folding expansion (Turkish İ -> i + combining dot) must never shift subsequent tag slices
    expect(
      parseSmTag("#TITLE:İstanbul;\n#ARTIST:DJ Test;\n#OFFSET:-0.125;", "ARTIST"),
    ).toBe("DJ Test");
    expect(
      parseSmOffsetSec("#TITLE:İstanbul;\n#ARTIST:DJ Test;\n#OFFSET:-0.125;"),
    ).toBe(-0.125);
    expect(parseSmOffsetSec("#TITLE:İİİ;\n#OFFSET:0.125;")).toBe(0.125);
    // Comments with #foo:bar or unclosed preceding tags must not swallow subsequent tags
    expect(
      parseSmTag(
        "// converted by tool #v2: https://example.com\n#TITLE:My Song;\n#ARTIST:DJ Test;",
        "TITLE",
      ),
    ).toBe("My Song");
    expect(
      parseSmTag("#GENRE:Pop\n#ARTIST:Real Artist;", "ARTIST"),
    ).toBe("Real Artist");
    // Adversarial malformed headers must stay strictly linear time (no ReDoS backtracking)
    const t0 = performance.now();
    expect(parseSmTag("#".repeat(20_000) + ":", "TITLE")).toBe("");
    expect(parseSmTag("#a:b".repeat(20_000), "TITLE")).toBe("");
    expect(performance.now() - t0).toBeLessThan(200);
  });

  it("sanitizes semicolons and CR/LF from tag values", () => {
    expect(sanitizeSmTagValue("My; Song\r\nTitle;  Now")).toBe("My Song Title Now");
  });

  it("updates existing tags cleanly without corrupting #BPMS or #NOTES", () => {
    const updated = updateSmMetadata(BASE_SM, {
      title: "Midnight; Drive\nRemix",
      artist: "Synth\r\nClub",
      offsetSec: 0.05,
    });
    expect(updated).toContain("#TITLE:Midnight Drive Remix;");
    expect(updated).toContain("#ARTIST:Synth Club;");
    expect(updated).toContain("#OFFSET:0.050;");
    expect(updated).toContain("#BPMS:0.000=140.000,64.000=150.000;");
    expect(updated).toContain("#MUSIC:track.mp3;");
    expect(updated).toContain("1000\n0100\n0010\n0001");
    expect(parseSmOffsetSec(updated)).toBe(0.05);
  });

  it("inserts missing header tags before #NOTES without touching notes", () => {
    const minimal = "#BPMS:0.000=120.000;\n#NOTES:\n1000\n;";
    const updated = updateSmMetadata(minimal, {
      title: "Inserted Title",
      artist: "New Artist",
      offsetSec: -0.025,
    });
    expect(updated).toContain("#TITLE:Inserted Title;");
    expect(updated).toContain("#ARTIST:New Artist;");
    expect(updated).toContain("#OFFSET:-0.025;");
    expect(updated).toContain("#BPMS:0.000=120.000;");
    expect(updated.indexOf("#TITLE:")).toBeLessThan(updated.indexOf("#NOTES:"));
    expect(updated.indexOf("#ARTIST:")).toBeLessThan(updated.indexOf("#NOTES:"));
    expect(updated.indexOf("#OFFSET:")).toBeLessThan(updated.indexOf("#NOTES:"));
    expect(updated.endsWith("#NOTES:\n1000\n;")).toBe(true);
  });

  it("does not modify #NOTES text that resembles header tags", () => {
    const weird = "#TITLE:Header;\n#OFFSET:0.000;\n#NOTES:\n#TITLE:DoNotTouch;\n;";
    const updated = updateSmMetadata(weird, { title: "Updated" });
    expect(updated).toContain("#TITLE:Updated;");
    expect(updated).toContain("#NOTES:\n#TITLE:DoNotTouch;\n;");
  });

  it("applies millisecond offset deltas cleanly with 3-decimal precision", () => {
    const plus15 = applySmOffsetDeltaMs(BASE_SM, 15);
    expect(parseSmOffsetSec(plus15)).toBe(-0.11);
    expect(plus15).toContain("#OFFSET:-0.110;");

    const backToZero = applySmOffsetDeltaMs(BASE_SM, 125);
    expect(parseSmOffsetSec(backToZero)).toBe(0);
    expect(backToZero).toContain("#OFFSET:0.000;");

    expect(applySmOffsetDeltaMs(BASE_SM, 0)).toBe(BASE_SM);
  });

  it("preserves CRLF line endings when present", () => {
    const crlf = "#BPMS:0.000=120.000;\r\n#NOTES:\r\n1000\r\n;";
    const updated = updateSmMetadata(crlf, { title: "CRLF Song" });
    expect(updated).toContain("#TITLE:CRLF Song;\r\n#NOTES:\r\n");
  });

  it("ignores // commented tags and embedded #TAG: substrings inside other tag values", () => {
    const tricky = [
      "// generated with #TITLE:Commented; #OFFSET:9.999;",
      "#TITLE:Mix #ARTIST:Fake Artist;",
      "#ARTIST:Real Artist; // #OFFSET:5.000;",
      "#OFFSET:-0.025;",
      "#NOTES:",
      "1000",
      ";",
    ].join("\n");

    expect(parseSmTag(tricky, "TITLE")).toBe("Mix #ARTIST:Fake Artist");
    expect(parseSmTag(tricky, "ARTIST")).toBe("Real Artist");
    expect(parseSmOffsetSec(tricky)).toBe(-0.025);

    const updated = updateSmMetadata(tricky, {
      artist: "Updated Artist",
      offsetSec: 0.1,
    });
    expect(updated).toContain("// generated with #TITLE:Commented; #OFFSET:9.999;");
    expect(updated).toContain("#TITLE:Mix #ARTIST:Fake Artist;");
    expect(updated).toContain("#ARTIST:Updated Artist; // #OFFSET:5.000;");
    expect(updated).toContain("#OFFSET:0.100;");
    expect(parseSmTag(updated, "TITLE")).toBe("Mix #ARTIST:Fake Artist");
    expect(parseSmTag(updated, "ARTIST")).toBe("Updated Artist");
    expect(parseSmOffsetSec(updated)).toBe(0.1);
  });

  it("does not swallow subsequent tags when an earlier tag is unclosed", () => {
    const unclosed = "#TITLE:Broken\n#ARTIST:Safe Artist;\n#NOTES:\n1000\n;";
    expect(parseSmTag(unclosed, "TITLE")).toBe("");
    expect(parseSmTag(unclosed, "ARTIST")).toBe("Safe Artist");
    const updated = updateSmMetadata(unclosed, { title: "Repaired" });
    expect(updated).toContain("#ARTIST:Safe Artist;");
    expect(updated).toContain("#TITLE:Repaired;");
  });
});
