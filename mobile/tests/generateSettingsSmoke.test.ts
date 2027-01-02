import fs from "node:fs";
import path from "node:path";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { AudioPreviewCard } from "../src/components/AudioPreviewCard";
import {
  GenerateScreen,
  clampPreviewTime,
  resolvePreviewAudioErrorMessage,
  stepPreviewTime,
} from "../src/screens/GenerateScreen";
import { SettingsScreen } from "../src/screens/SettingsScreen";

describe("mobile generate, settings, and copy hygiene smoke renders", () => {
  it("renders GenerateScreen pre-generate studio with audio preview, title/artist inputs, and cover picker", () => {
    const html = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "idle",
        selectedAudio: {
          filename: "my-song.mp3",
          title: "my song",
          mimeType: "audio/mpeg",
          ext: "mp3",
          sizeBytes: 2_500_000,
          durationSec: 95,
          blob: new Blob(["abc"], { type: "audio/mpeg" }),
        },
        customTitle: "My Song",
        customArtist: "Studio Artist",
        customCover: null,
        elapsedSec: 0,
        statusHint: "Ready",
        errorMsg: null,
        pendingJob: null,
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(html).toContain("Audio preview");
    expect(html).toContain("Play audio preview");
    expect(html).toContain("Preview audio position");
    expect(html).toContain("Rewind preview (−10s)");
    expect(html).toContain("Skip preview forward (+10s)");
    expect(html).toContain("−10s");
    expect(html).toContain("+10s");
    expect(html).toContain("sc-preview-range");
    expect(html).toContain("my-song.mp3");
    expect(html).toContain("Song Title");
    expect(html).toContain("Artist (optional)");
    expect(html).toContain("Cover art");
    expect(html).toContain("Default");
    expect(html).not.toContain('id="sc-gen-title"');
    expect(html).not.toContain('id="sc-gen-artist"');
    expect(html).toContain('role="region" aria-label="Audio preview"');
    expect(html).toContain('aria-label="Cover art, default: choose custom cover image"');
    expect(html).toContain('aria-label="Choose cover image"');
    expect(html).toContain('aria-label="Change audio file"');

    // Direct AudioPreviewCard SSR check for atomic previewError status
    const previewErrHtml = renderToStaticMarkup(
      createElement(AudioPreviewCard, {
        filename: "clip.ogg",
        sizeBytes: 512_000,
        previewState: "idle",
        previewTime: 0,
        previewDuration: 0,
        fallbackDurationSec: 0,
        previewError: "Preview could not play this format.",
        onTogglePreview: () => {},
        onSeekPreview: () => {},
        onStepPreview: () => {},
      }),
    );
    expect(previewErrHtml).toMatch(
      /<p\b(?=[^>]*\brole="status")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*>Preview could not play this format\.<\/p>/,
    );

    // Custom cover set exposes disambiguating "Change cover image" label alongside "Change audio file"
    const customCoverHtml = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "idle",
        selectedAudio: {
          filename: "my-song.mp3",
          title: "my song",
          mimeType: "audio/mpeg",
          ext: "mp3",
          sizeBytes: 2_500_000,
          durationSec: 95,
          blob: new Blob(["abc"], { type: "audio/mpeg" }),
        },
        customTitle: "My Song",
        customArtist: "",
        customCover: {
          filename: "cover.png",
          mimeType: "image/png",
          bytes: new Uint8Array([1, 2, 3]),
          previewUrl: "blob:cover",
        },
        elapsedSec: 0,
        statusHint: "Ready",
        errorMsg: null,
        pendingJob: null,
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(customCoverHtml).toContain(
      'aria-label="cover.png, custom cover: change image"',
    );
    expect(customCoverHtml).toContain('aria-label="Change cover image"');
    expect(customCoverHtml).toContain('aria-label="Change audio file"');
    expect(customCoverHtml).toContain('aria-label="Remove custom cover"');
    expect(html).not.toContain("—");
    expect(html).not.toContain("pt-safe-top");
    expect(html).toContain("Generate Chart");

    // Preview seek helpers clamp cleanly & error/session helpers behave deterministically
    expect(clampPreviewTime(-5, 95)).toBe(0);
    expect(clampPreviewTime(120, 95)).toBe(95);
    expect(clampPreviewTime(Number.NaN, 95)).toBe(0);
    expect(stepPreviewTime(4, -10, 95)).toBe(0);
    expect(stepPreviewTime(12, 10, 95)).toBe(22);
    expect(stepPreviewTime(90, 10, 95)).toBe(95);

    expect(resolvePreviewAudioErrorMessage({ name: "AbortError" })).toBeNull();
    expect(resolvePreviewAudioErrorMessage({ name: "NotSupportedError" })).toContain(
      "still generate a chart",
    );
    expect(resolvePreviewAudioErrorMessage(new Error("decode failed"))).toContain(
      "Tap Play to try again",
    );

    // Unknown duration (durationSec=0) announces unknown duration instead of "0:01"
    const unknownDurHtml = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "idle",
        selectedAudio: {
          filename: "stream.ogg",
          title: "stream",
          mimeType: "audio/ogg",
          ext: "ogg",
          sizeBytes: 1_200_000,
          durationSec: 0,
          blob: new Blob(["abc"], { type: "audio/ogg" }),
        },
        customTitle: "Stream",
        customArtist: "",
        customCover: null,
        elapsedSec: 0,
        statusHint: "Ready",
        errorMsg: null,
        pendingJob: null,
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(unknownDurHtml).toContain("of unknown duration");
    expect(unknownDurHtml).not.toContain("of 0:01");
    expect(unknownDurHtml).toContain("disabled:cursor-not-allowed");
    expect(unknownDurHtml).toMatch(/aria-label="Preview audio position"[^>]*disabled=""|disabled=""[^>]*aria-label="Preview audio position"/);
    expect(unknownDurHtml).toMatch(/aria-label="Rewind preview \(−10s\)"[^>]*disabled=""|disabled=""[^>]*aria-label="Rewind preview \(−10s\)"/);
    expect(unknownDurHtml).toMatch(/aria-label="Skip preview forward \(\+10s\)"[^>]*disabled=""|disabled=""[^>]*aria-label="Skip preview forward \(\+10s\)"/);
    const titleLabelFor = unknownDurHtml.match(/<label\b[^>]*for="([^"]+)"[^>]*>Song Title<\/label>/)?.[1] ?? "";
    expect(titleLabelFor, "Missing Song Title label for attribute").toBeTruthy();
    const titleInputTag =
      unknownDurHtml.match(
        new RegExp(`<input\\b[^>]*id="${titleLabelFor.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"[^>]*>`),
      )?.[0] ?? "";
    expect(titleInputTag).toMatch(/\brequired(?:="")?(?=[\s>])/);
    expect(titleInputTag).toContain('aria-required="true"');
    const artistLabelFor =
      unknownDurHtml.match(/<label\b[^>]*for="([^"]+)"[^>]*>Artist \(optional\)<\/label>/)?.[1] ?? "";
    expect(artistLabelFor, "Missing Artist label for attribute").toBeTruthy();
    expect(artistLabelFor).not.toBe(titleLabelFor);
    expect(unknownDurHtml).toMatch(
      new RegExp(`<input\\b[^>]*id="${artistLabelFor.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"[^>]*>`),
    );

    // Non-finite and negative durationSec values never leak NaN/Infinity into range or progress bar
    for (const badDur of [Number.NaN, -5, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      const badDurHtml = renderToStaticMarkup(
        createElement(GenerateScreen, {
          phase: "idle",
          selectedAudio: {
            filename: "broken.mp3",
            title: "Broken",
            ext: "mp3",
            mimeType: "audio/mpeg",
            sizeBytes: 1234,
            durationSec: badDur,
            blob: new Blob([new Uint8Array(4)], { type: "audio/mpeg" }),
          },
          customTitle: "Broken",
          customArtist: "",
          customCover: null,
          elapsedSec: 0,
          statusHint: "Ready",
          errorMsg: null,
          pendingJob: null,
          onChangeTitle: () => {},
          onChangeArtist: () => {},
          onChangeCover: () => {},
          onPickAudio: () => {},
          onStartGenerate: () => {},
          onClearSelected: () => {},
          onResumePending: () => {},
          onDiscardPending: () => {},
        }),
      );
      expect(badDurHtml).not.toContain("NaN");
      expect(badDurHtml).not.toContain("Infinity");
      expect(badDurHtml).toContain("of unknown duration");
      const badRange = badDurHtml.match(/<input\b[^>]*type="range"[^>]*>/)?.[0] ?? "";
      expect(badRange).toContain('max="1"');
      expect(badRange).toContain('value="0"');
      expect(badDurHtml).toContain("width:0%");
    }
  });

  it("renders GenerateScreen honest 3-step live pipeline with indeterminate bar and player-first copy", () => {
    const uploadingHtml = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "uploading",
        selectedAudio: null,
        customTitle: "Midnight Run",
        customArtist: "",
        customCover: null,
        elapsedSec: 3,
        statusHint: "Uploading your song…",
        errorMsg: null,
        pendingJob: null,
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    const upProgressTag = uploadingHtml.match(/<div\b[^>]*role="progressbar"[^>]*>/)?.[0] ?? "";
    expect(upProgressTag).toContain('aria-valuetext="Uploading audio"');
    expect(uploadingHtml).toMatch(/<li\b[^>]*aria-current="step"[^>]*>[\s\S]*?Uploading audio<\/span><\/li>/);
    const upStatusSpan = uploadingHtml.match(/<span\b[^>]*role="status"[^>]*>[\s\S]*?<\/span>/)?.[0] ?? "";
    expect(upStatusSpan).toContain('aria-live="polite"');
    expect(upStatusSpan).toContain('aria-atomic="true"');
    expect(upStatusSpan).toContain("Uploading your song…");
    expect(upStatusSpan).not.toContain("Safe to switch apps");

    // Even at 56s elapsed while chart creation is still running, never falsely complete step 2 or show backend jargon.
    const html = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "generating",
        selectedAudio: null,
        customTitle: "Midnight Run",
        customArtist: "",
        customCover: null,
        elapsedSec: 56,
        statusHint: "Working on charts.",
        errorMsg: null,
        pendingJob: null,
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(html).toContain("Uploading audio");
    expect(html).toContain("Creating charts");
    expect(html).toContain("Saving to Library");
    expect(html).toContain("sc-progress-indeterminate");
    expect(html).not.toContain("aria-valuenow");
    expect(html).toContain("Taking a moment to start up");
    expect(html).not.toMatch(/cloud GPU|cold start/i);
    expect(html.match(/role="progressbar"/g)?.length).toBe(1);
    const genProgressTag = html.match(/<div\b[^>]*role="progressbar"[^>]*>/)?.[0] ?? "";
    expect(genProgressTag).toContain('aria-valuetext="Creating charts"');
    expect(html).toContain('aria-busy="true"');
    expect(html).toMatch(/<li\b[^>]*>[\s\S]*?<span\b[^>]*aria-hidden="true"[^>]*>[\s\S]*?<\/span><span>Uploading audio<\/span><span class="sr-only"> \(completed\)<\/span><\/li>/);
    expect(html).toMatch(/<li\b[^>]*aria-current="step"[^>]*>[\s\S]*?<span\b[^>]*aria-hidden="true"[^>]*>2<\/span><span>Creating charts<\/span><\/li>/);
    const genStatusSpan = html.match(/<span\b[^>]*role="status"[^>]*>[\s\S]*?<\/span>/)?.[0] ?? "";
    expect(genStatusSpan).toContain('aria-live="polite"');
    expect(genStatusSpan).toContain('aria-atomic="true"');
    expect(genStatusSpan).not.toContain("aria-busy=");
    expect(genStatusSpan).not.toContain("0:56");
    expect(genStatusSpan).not.toContain("Safe to switch apps");

    // Only once real saving begins should the bar fill deterministically to 100%
    const savingHtml = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "saving",
        selectedAudio: null,
        customTitle: "Midnight Run",
        customArtist: "",
        customCover: null,
        elapsedSec: 58,
        statusHint: "Saving to your library…",
        errorMsg: null,
        pendingJob: null,
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(savingHtml).not.toContain("sc-progress-indeterminate");
    expect(savingHtml).toContain('aria-valuenow="100"');
    expect(savingHtml).toContain('aria-valuetext="100%, Saving to Library"');
    expect(savingHtml).toMatch(/<li\b[^>]*aria-current="step"[^>]*>[\s\S]*?Saving to Library<\/span><\/li>/);
    const savingStatusSpan = savingHtml.match(/<span\b[^>]*role="status"[^>]*>[\s\S]*?<\/span>/)?.[0] ?? "";
    expect(savingStatusSpan).toContain('aria-live="polite"');
    expect(savingStatusSpan).toContain('aria-atomic="true"');
    expect(savingStatusSpan).toContain("Saving to your library…");
    expect(savingStatusSpan).not.toContain("aria-busy=");
  });

  it("renders GenerateScreen with pending-job resume banner and minimal privacy line", () => {
    const html = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "idle",
        selectedAudio: null,
        customTitle: "",
        customArtist: "",
        customCover: null,
        elapsedSec: 0,
        statusHint: "Ready",
        errorMsg: null,
        pendingJob: {
          jobId: "job-1",
          localAudioPath: "pending/job-1.mp3",
          audioFilename: "track.mp3",
          audioMimeType: "audio/mpeg",
          audioSizeBytes: 1234,
          title: "Pending Track",
          createdAt: 1,
        },
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(html).toContain("Chart ready to resume");
    expect(html).toContain("Pending Track");
    const pendingSectionTag =
      html.match(/<section\b[^>]*aria-label="Pending chart"[^>]*>/)?.[0] ?? "";
    expect(pendingSectionTag, "Pending chart section missing aria-label").toBeTruthy();
    expect(pendingSectionTag).not.toContain('role="status"');
    const pendingStatusDiv =
      html.match(/<div\b[^>]*role="status"[^>]*>[\s\S]*?<\/div>/)?.[0] ?? "";
    expect(pendingStatusDiv).toContain('aria-live="polite"');
    expect(pendingStatusDiv).toContain('aria-atomic="true"');
    expect(pendingStatusDiv).toContain("Chart ready to resume");
    expect(pendingStatusDiv).not.toContain("<button");
    expect(html).toContain("Select Audio File");
    expect(html).toContain("We never save your audio.");
    expect(html).not.toMatch(/(?:Your )?audio is (?:removed|not kept|deleted|never stored online)/i);
    expect(html).not.toMatch(/ephemerally|storage permission|system picker|our servers/i);

    // Pure idle Add Song screen stays calm and task-focused: zero marketing pitch strips, fake 01-03 <ol>, or idle cyan chrome
    const idleHtml = renderToStaticMarkup(
      createElement(GenerateScreen, {
        phase: "idle",
        selectedAudio: null,
        customTitle: "",
        customArtist: "",
        customCover: null,
        elapsedSec: 0,
        statusHint: "Ready",
        errorMsg: null,
        pendingJob: null,
        onChangeTitle: () => {},
        onChangeArtist: () => {},
        onChangeCover: () => {},
        onPickAudio: () => {},
        onStartGenerate: () => {},
        onClearSelected: () => {},
        onResumePending: () => {},
        onDiscardPending: () => {},
      }),
    );
    expect(idleHtml).toContain("Select Audio File");
    expect(idleHtml).toContain("We never save your audio.");
    expect(idleHtml).not.toMatch(/(?:Your )?audio is (?:removed|not kept|deleted|never stored online)/i);
    expect(idleHtml).not.toContain("<ol");
    expect(idleHtml).not.toContain("<dl");
    expect(idleHtml).not.toMatch(/\b(?:Any song|Beat-synced|5 levels|5 difficulties)\b/i);
    expect(
      idleHtml.replace(
        /focus-visible:ring-\[#38BDF8\](?:\/(?:[1-9]\d|100)\b)?(?!\/)/g,
        "",
      ),
    ).not.toMatch(/#(?:38BDF8|7DD3FC)/i);
  });

  it("renders frameless SettingsScreen with Gameplay, Audio Sync Calibrate, Storage, and Privacy Policy (zero raw sliders or backend filler)", () => {
    const html = renderToStaticMarkup(
      createElement(SettingsScreen, {
        settings: {
          audioOffsetMs: 35,
          hapticsEnabled: true,
          scrollDirection: "down",
          scrollSpeed: 1.5,
        },
        storageBytes: 4 * 1024 * 1024,
        userSongCount: 2,
        clearingCache: false,
        onChangeOffset: () => {},
        onToggleHaptics: () => {},
        onChangeScrollDirection: () => {},
        onChangeScrollSpeed: () => {},
        onClearCache: () => {},
      }),
    );
    expect(html).toContain("Gameplay");
    expect(html).toContain(">Down<");
    expect(html).toContain(">Up<");
    expect(html).toContain("Scroll Speed");
    expect(html).toContain("1.5x");
    expect(html).toContain("−");
    expect(html).toContain("Vibration");
    expect(html).toContain('role="switch"');
    expect(html).toContain("Audio Sync");
    expect(html).toContain("+35 ms");
    expect(html).toContain(">Calibrate<");
    expect(html).toContain("Storage");
    expect(html).toContain("2 saved songs (4.0 MB)");
    expect(html).toContain("https://stepcov.net/privacy");
    expect(html).not.toContain("pt-safe-top");
    expect(html).not.toContain('type="range"');
    expect(html).not.toContain("aria-busy=");
    expect(html).toContain('role="group" aria-label="Scroll speed"');
    expect(html).toMatch(
      /<span\b(?=[^>]*\brole="status")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*>1\.5x<\/span>/,
    );
    expect(html).toMatch(
      /<p\b(?=[^>]*\brole="status")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*>\+35 ms<\/p>/,
    );
    expect(html).toMatch(
      /<button\b[^>]*role="switch"[^>]*aria-label="Toggle vibration"[^>]*><span aria-hidden="true"/,
    );
    expect(html).not.toMatch(/0\.25x steps|receptors|Daily Free Quota|Positive values|temporary export/i);

    const clearingHtml = renderToStaticMarkup(
      createElement(SettingsScreen, {
        settings: {
          audioOffsetMs: 35,
          hapticsEnabled: true,
          scrollDirection: "down",
          scrollSpeed: 1.5,
        },
        storageBytes: 4 * 1024 * 1024,
        userSongCount: 2,
        clearingCache: true,
        onChangeOffset: () => {},
        onToggleHaptics: () => {},
        onChangeScrollDirection: () => {},
        onChangeScrollSpeed: () => {},
        onClearCache: () => {},
      }),
    );
    const clearingBtn =
      clearingHtml.match(/<button\b[^>]*>Clearing…<\/button>/)?.[0] ?? "";
    expect(clearingBtn).toContain('disabled=""');
    expect(clearingBtn).toContain('aria-busy="true"');
    expect(clearingBtn).toContain("disabled:cursor-not-allowed");
  });

  it("enforces minimalist mobile copy hygiene and tactile back/exit affordance across all mobile screens", () => {
    const mobileSrc = path.resolve(process.cwd(), "src");
    const filesToCheck = [
      path.join(mobileSrc, "App.tsx"),
      path.join(mobileSrc, "services", "cloudApi.ts"),
      ...fs
        .readdirSync(path.join(mobileSrc, "hooks"))
        .filter((f) => f.endsWith(".ts") || f.endsWith(".tsx"))
        .map((f) => path.join(mobileSrc, "hooks", f)),
      ...fs
        .readdirSync(path.join(mobileSrc, "screens"))
        .filter((f) => f.endsWith(".tsx"))
        .map((f) => path.join(mobileSrc, "screens", f)),
    ];

    const forbidden: Array<[string, RegExp]> = [
      ["cloud GPU", /\bcloud GPU\b/i],
      ["cold starts", /\bcold starts?\b/i],
      ["ephemerally", /\bephemerally\b/i],
      ["storage permission", /\bstorage permission\b/i],
      ["system picker", /\bsystem picker\b/i],
      ["0.25x steps", /0\.25x steps/i],
      ["encoder delay", /\bencoder delay\b/i],
      ["Daily Free Quota", /\bDaily Free Quota\b/i],
      ["Positive values delay", /Positive values delay arrows/i],
      ["verification nonce", /\bverification nonce\b/i],
      ["Watch (Autoplay)", /Watch \(Autoplay\)/],
    ];

    for (const filePath of filesToCheck) {
      const raw = fs.readFileSync(filePath, "utf-8");
      const cleaned = raw
        .replace(/\{\/\*[\s\S]*?\*\/\}/g, "")
        .replace(/\/\*[\s\S]*?\*\//g, "")
        .replace(/^\s*\/\/.*$/gm, "");
      for (const [label, re] of forbidden) {
        expect(cleaned, `"${label}" leaked into ${path.basename(filePath)}`).not.toMatch(re);
      }
    }

    // PlayPauseOverlay Pause bottom button must be tactile bordered "<BackIcon /> Back to library" (never bare "Library")
    const playPauseSrc = fs.readFileSync(
      path.join(mobileSrc, "screens", "PlayPauseOverlay.tsx"),
      "utf-8",
    );
    expect(playPauseSrc).toContain("<span>Back to library</span>");
    expect(playPauseSrc).toContain("bg-[#0B0F18] border border-white/[0.1]");
    expect(playPauseSrc).not.toMatch(/>\s*Library\s*</);
  });

});
