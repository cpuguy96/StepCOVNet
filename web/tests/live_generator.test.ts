import JSZip from "jszip";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import {
  buildStepManiaSmFile,
  buildStepManiaZip,
} from "../src/components/chart/SmPackager";
import {
  formatTrackDuration,
  isAudiusLinkInput,
} from "../src/components/AudiusSongBrowser";
import LiveGenerator, {
  UserFacingError,
  canAcceptUpload,
  getBusyStatusHint,
  getDropzoneUiState,
  isGenerationActive,
  toFriendlyUploadError,
  type GeneratedChartResult,
} from "../src/components/LiveGenerator";
import { selectStudioTrack } from "../src/components/StudioWidget";

describe("LiveGenerator upload lock while generating", () => {
  it("blocks new uploads whenever busy or inFlight is true", () => {
    expect(canAcceptUpload(false, false)).toBe(true);
    expect(canAcceptUpload(true, false)).toBe(false);
    expect(canAcceptUpload(false, true)).toBe(false);
    expect(canAcceptUpload(true, true)).toBe(false);
    expect(canAcceptUpload("idle", false)).toBe(true);
    expect(canAcceptUpload("checking", false)).toBe(false);
    expect(canAcceptUpload("verifying", false)).toBe(false);
    expect(canAcceptUpload("generating", false)).toBe(false);
  });

  it("never claims generation is running before Turnstile verification is approved", () => {
    expect(isGenerationActive("idle")).toBe(false);
    expect(isGenerationActive("checking")).toBe(false);
    expect(isGenerationActive("verifying")).toBe(false);
    expect(isGenerationActive("generating")).toBe(true);

    const checking = getDropzoneUiState("checking");
    expect(checking.ariaDisabled).toBe(true);
    expect(checking.headline).not.toMatch(/generat/i);
    expect(checking.ctaLabel).not.toMatch(/generat/i);

    const verifyingAuto = getDropzoneUiState("verifying", false);
    expect(verifyingAuto.ariaDisabled).toBe(true);
    expect(verifyingAuto.tabIndex).toBe(-1);
    expect(verifyingAuto.headline).toContain("Verifying");
    expect(verifyingAuto.headline).not.toMatch(/generat/i);
    expect(verifyingAuto.ctaLabel).toBe("Verifying…");
    expect(getBusyStatusHint(25, "verifying", false)).not.toContain(
      "Still building your chart",
    );
    expect(getBusyStatusHint(25, "verifying", false)).not.toMatch(/cloud GPU/i);

    const verifyingInteractive = getDropzoneUiState("verifying", true);
    expect(verifyingInteractive.ariaDisabled).toBe(true);
    expect(verifyingInteractive.headline).toContain("Verification needed");
    expect(verifyingInteractive.ctaLabel).toBe("Waiting for verification…");
    expect(getBusyStatusHint(25, "verifying", true)).toContain(
      "security check above",
    );
    expect(getBusyStatusHint(25, "verifying", true)).not.toContain(
      "Still building your chart",
    );
    expect(getBusyStatusHint(25, "verifying", true)).not.toMatch(/cloud GPU/i);
  });

  it("disables dropzone affordances and switches copy while busy", () => {
    const idle = getDropzoneUiState(false);
    expect(idle.ariaDisabled).toBe(false);
    expect(idle.tabIndex).toBe(0);
    expect(idle.headline).toBe("Drop your song here");
    expect(idle.subtext).toContain("M4A");
    expect(idle.subtext).toContain("We never save your audio.");
    expect(idle.ctaLabel).toBe("Choose Audio File");

    const busy = getDropzoneUiState(true);
    expect(busy.ariaDisabled).toBe(true);
    expect(busy.tabIndex).toBe(-1);
    expect(busy.headline).toContain("Generating");
    expect(busy.subtext).toContain("Cancel");
    expect(busy.ctaLabel).toBe("Generating…");

    expect(getBusyStatusHint(0, "checking")).toBe(
      "Checking audio format and duration…",
    );
    expect(getBusyStatusHint(0, "verifying", false)).toBe(
      "Completing quick security check before uploading…",
    );
    expect(getBusyStatusHint(0)).toContain("15–30s");
    expect(getBusyStatusHint(19)).toContain("15–30s");
    expect(getBusyStatusHint(20)).toContain("Still building your chart");
    expect(getBusyStatusHint(20)).not.toMatch(/cloud\s+GPU/i);

    // Never expose raw browser TypeError/SyntaxError messages to players; only intentional UserFacingError messages pass through
    expect(toFriendlyUploadError(new TypeError("Failed to fetch"))).toBe(
      "Could not make a chart for this song. Please try again.",
    );
    expect(toFriendlyUploadError(new SyntaxError("Unexpected token '<'"))).toBe(
      "Could not make a chart for this song. Please try again.",
    );
    expect(toFriendlyUploadError(new UserFacingError("Security check failed. Please try again."))).toBe(
      "Security check failed. Please try again.",
    );
  });

  it("renders Audius search by default, enabled dropzone in upload tab, and coming-soon gate when disabled", () => {
    const browseHtml = renderToStaticMarkup(
      createElement(LiveGenerator, { onGenerated: () => {} }),
    );
    expect(browseHtml).toContain('role="tablist"');
    expect(browseHtml).toContain("Search songs");
    expect(browseHtml).toContain("Upload file");
    expect(browseHtml).toContain("Search or paste Audius link");
    expect(browseHtml).toContain("Streamed via");
    expect(browseHtml).toContain('rel="noopener noreferrer"');
    expect(browseHtml).toContain("Electronic");
    expect(browseHtml).toContain('aria-busy="true"');
    expect(browseHtml).toContain("<audio");

    const uploadHtml = renderToStaticMarkup(
      createElement(LiveGenerator, {
        initialSource: "upload",
        onGenerated: () => {},
      }),
    );
    expect(uploadHtml).toContain('aria-disabled="false"');
    expect(uploadHtml).toContain("Choose Audio File");
    expect(uploadHtml).toContain('aria-label="Supported audio formats"');
    expect(uploadHtml).toContain(">M4A<");
    expect(uploadHtml).toContain("We never save your audio.");
    expect(uploadHtml).not.toMatch(/(?:Your )?audio is (?:not kept|removed|deleted|never stored online)/i);
    expect(uploadHtml).not.toContain("Upload a song to begin");
    expect(uploadHtml).not.toContain(">Waiting<");

    const disabledHtml = renderToStaticMarkup(
      createElement(LiveGenerator, { disabled: true, onGenerated: () => {} }),
    );
    expect(disabledHtml).toContain("coming soon");
    expect(disabledHtml).not.toContain("bg-[#38BDF8]/[0.1]");
  });

  it("detects Audius links, formats durations, and builds .sm-only chart exports for streamed songs", async () => {
    expect(isAudiusLinkInput("https://audius.co/artist/my-song")).toBe(true);
    expect(isAudiusLinkInput("audius.co/artist/my-song")).toBe(true);
    expect(isAudiusLinkInput("https://youtube.com/watch?v=123")).toBe(false);
    expect(isAudiusLinkInput("electronic dance")).toBe(false);

    expect(formatTrackDuration(199)).toBe("3:19");
    expect(formatTrackDuration(65)).toBe("1:05");
    expect(formatTrackDuration(0)).toBe("0:00");
    expect(formatTrackDuration(-5)).toBe("0:00");

    const { smBlob, smFilename, folderName } = buildStepManiaSmFile({
      title: "Golden Skin: Remix",
      smText:
        "#TITLE:Old;\n#MUSIC:tmp.mp3;\n#BANNER:old.png;\n#BACKGROUND:oldbg.png;\n#NOTES:\n",
      audioFilename: "golden_skin.mp3",
    });
    expect(folderName).toBe("Golden Skin_ Remix");
    expect(smFilename).toBe("Golden Skin_ Remix.sm");
    const smOut = await smBlob.text();
    expect(smOut).toContain("#TITLE:Golden Skin Remix;");
    expect(smOut).toContain(`#MUSIC:${folderName}.mp3;`);
    expect(smOut).toContain("#BANNER:;");
    expect(smOut).toContain("#BACKGROUND:;");
  });

  it("preserves the user's generated song when switching to samples and back", () => {
    const uploaded: GeneratedChartResult = {
      title: "My Track",
      smText: "#TITLE:My Track;",
      audioUrl: "blob:owned",
      audioFilename: "my-track.mp3",
      audioBlob: new Blob([new Uint8Array([1, 2, 3])]),
      bpm: 140,
    };
    const sampleIds = ["sample-a", "sample-b", "sample-c"];
    const initial = {
      uploadedTrack: uploaded,
      viewingUploaded: true,
      sampleIdx: 0,
    };

    const onSample = selectStudioTrack(initial, "sample-b", sampleIds);
    expect(onSample.viewingUploaded).toBe(false);
    expect(onSample.sampleIdx).toBe(1);
    expect(onSample.uploadedTrack).toBe(uploaded);

    const backToUploaded = selectStudioTrack(
      onSample,
      "__uploaded__",
      sampleIds,
    );
    expect(backToUploaded.viewingUploaded).toBe(true);
    expect(backToUploaded.uploadedTrack).toBe(uploaded);

    const ignoredWithoutUpload = selectStudioTrack(
      { uploadedTrack: null, viewingUploaded: false, sampleIdx: 2 },
      "__uploaded__",
      sampleIds,
    );
    expect(ignoredWithoutUpload.viewingUploaded).toBe(false);
    expect(ignoredWithoutUpload.sampleIdx).toBe(2);
  });

  it("packages an uploaded song with .sm, local audioBlob, and PNG art into a valid StepMania ZIP", async () => {
    const fakePng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    const audioBytes = new Uint8Array([0x49, 0x44, 0x33, 0x03, 0x00, 0x01, 0x02]);
    const { zipBlob, zipFilename, folderName } = await buildStepManiaZip({
      title: "My Track: Live!",
      smText: "#TITLE:Old;\n#MUSIC:tmp_uuid.mp3;\n#BANNER:old.png;\n#BACKGROUND:oldbg.png;\n#NOTES:\n",
      audioData: new Blob([audioBytes], { type: "audio/mpeg" }),
      audioFilename: "my_track.mp3",
      bannerData: fakePng,
      backgroundData: fakePng,
    });

    expect(folderName).toBe("My Track_ Live!");
    expect(zipFilename).toBe("My Track_ Live!.zip");

    const archive = await JSZip.loadAsync(await zipBlob.arrayBuffer());
    const smFile = archive.file(`${folderName}/${folderName}.sm`);
    const audioFile = archive.file(`${folderName}/${folderName}.mp3`);
    const bannerFile = archive.file(`${folderName}/banner.png`);
    const bgFile = archive.file(`${folderName}/bg.png`);

    expect(smFile).not.toBeNull();
    expect(audioFile).not.toBeNull();
    expect(bannerFile).not.toBeNull();
    expect(bgFile).not.toBeNull();

    const smOut = await smFile!.async("string");
    expect(smOut).toContain(`#MUSIC:${folderName}.mp3;`);
    expect(smOut).toContain("#BANNER:banner.png;");
    expect(smOut).toContain("#BACKGROUND:bg.png;");
    expect(await audioFile!.async("uint8array")).toEqual(audioBytes);
    expect(await bannerFile!.async("uint8array")).toEqual(fakePng);
  });
});

