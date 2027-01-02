import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { BottomNav } from "../src/components/BottomNav";
import {
  OverlayLoadingFallback,
  TabLoadingFallback,
} from "../src/components/ChunkErrorBoundary";
import { LibraryScreen } from "../src/screens/LibraryScreen";
import { SongEditSheet } from "../src/screens/SongEditSheet";
import { SongPrepSheet } from "../src/screens/SongPrepSheet";
import { SAMPLE_SONGS } from "./_smokeFixtures";

describe("mobile screen smoke renders", () => {
  it("renders BottomNav with 3 accessible tabs and pending indicator", () => {
    const html = renderToStaticMarkup(
      createElement(BottomNav, {
        activeTab: "library",
        hasPendingJob: true,
        onSelectTab: () => {},
      }),
    );
    expect(html).toContain("Library");
    expect(html).toContain("Add Song");
    expect(html).toContain("Settings");
    expect(html).toContain('aria-current="page"');
    // Visual dot must be aria-hidden; accessible pending status lives in sr-only text inside the Add Song <button>.
    expect(html).not.toMatch(/<span\b[^>]*aria-label=/);
    const addSongBtnMatch = html.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Add Song(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(addSongBtnMatch, "Missing Add Song <button> in BottomNav").not.toBeNull();
    expect(addSongBtnMatch![0]).toContain(
      '<span aria-hidden="true" class="absolute -top-0.5 -right-1.5 w-2 h-2 rounded-full bg-[#38BDF8] ring-2 ring-[#080C14]"></span>',
    );
    expect(addSongBtnMatch![0]).toContain(
      '<span class="sr-only"> (Generation in progress)</span>',
    );

    // Without a pending job, neither visual dot nor sr-only indicator is rendered.
    const idleHtml = renderToStaticMarkup(
      createElement(BottomNav, {
        activeTab: "library",
        hasPendingJob: false,
        onSelectTab: () => {},
      }),
    );
    expect(idleHtml).not.toContain("Generation in progress");
    expect(idleHtml).not.toContain("bg-[#38BDF8]");

    // OverlayLoadingFallback renders a dedicated atomic role="status" with sr-only label (zero aria-busy suppression)
    // and keeps Cancel outside the live region without flashing initially.
    const loadingInitHtml = renderToStaticMarkup(
      createElement(OverlayLoadingFallback, {
        label: "Loading song info",
        onCancel: () => {},
      }),
    );
    const loadingStatusBlock =
      loadingInitHtml.match(/<div\b[^>]*role="status"[^>]*>[\s\S]*?<\/div>/)?.[0] ?? "";
    expect(loadingStatusBlock).toContain('aria-live="polite"');
    expect(loadingStatusBlock).toContain('aria-atomic="true"');
    expect(loadingStatusBlock).toContain('<span class="sr-only">Loading song info</span>');
    expect(loadingInitHtml).not.toContain("aria-busy=");
    expect(loadingInitHtml).not.toContain(">Cancel<");

    // When onCancel is omitted, even initialShowCancel: true must not render a dead Cancel button.
    const loadingNoCancelHtml = renderToStaticMarkup(
      createElement(OverlayLoadingFallback, {
        label: "Loading song info",
        initialShowCancel: true,
      }),
    );
    expect(loadingNoCancelHtml).not.toContain(">Cancel<");

    // When onCancel is provided and delayed reveal fires, Cancel renders outside role="status" as an accessible >=44px button.
    const loadingCancelHtml = renderToStaticMarkup(
      createElement(OverlayLoadingFallback, {
        label: "Loading song info",
        onCancel: () => {},
        initialShowCancel: true,
      }),
    );
    const loadingCancelStatusBlock =
      loadingCancelHtml.match(/<div\b[^>]*role="status"[^>]*>[\s\S]*?<\/div>/)?.[0] ?? "";
    expect(loadingCancelStatusBlock).not.toContain("<button");
    expect(loadingCancelHtml).toMatch(
      /<button\b[^>]*type="button"[^>]*min-h-\[44px\][^>]*focus-visible:ring-2[^>]*>Cancel<\/button>/,
    );

    const tabFallbackHtml = renderToStaticMarkup(createElement(TabLoadingFallback));
    expect(tabFallbackHtml).toContain('role="status"');
    expect(tabFallbackHtml).toContain('aria-live="polite"');
    expect(tabFallbackHtml).toContain('aria-atomic="true"');
    expect(tabFallbackHtml).toContain('<span class="sr-only">Loading view</span>');
    expect(tabFallbackHtml).not.toContain("aria-busy=");
  });

  it("renders LibraryScreen with filter pills, tap-anywhere rows, jacket priority, and personal best", () => {
    const html = renderToStaticMarkup(
      createElement(LibraryScreen, {
        songs: SAMPLE_SONGS,
        personalBests: {
          "starter-1::Hard": {
            bestAccuracy: 96.4,
            bestGrade: "S",
            bestMaxCombo: 120,
            updatedAt: 1,
          },
        },
        loading: false,
        onPlaySong: () => {},
        onEditSong: () => {},
        onGoToGenerate: () => {},
      }),
    );
    expect(html).toContain("My Songs");
    expect(html).toContain("Starters");
    expect(html).toContain("Starter Tracks");
    expect(html).toContain("My Saved Track");
    expect(html).toContain("Cyberpunk Moonlight");
    expect(html).toContain("Lv 4–9");
    expect(html).toContain("S 96%");
    expect(html).not.toMatch(/<span\b[^>]*aria-label(?:ledby)?=/);
    expect(html).toContain("Open Cyberpunk Moonlight");
    expect(html).toContain("Play Cyberpunk Moonlight");
    expect(html).toContain("More options for My Saved Track");
    // Square thumbnails prefer jacketUrl > backgroundUrl > bannerUrl and crop *-bg.png footer sliver
    expect(html).toContain('src="./samples/cyberpunk-moonlight-bg.png"');
    expect(html).toContain("scale-[1.28]");
    expect(html).not.toContain('src="./samples/cyberpunk-moonlight-banner.png"');
    expect(html).toContain('src="file:///songs/user-1/jacket.jpg"');
    expect(html).not.toContain('src="file:///songs/user-1/banner.png"');
    expect(html).not.toContain("pt-safe-top");

    const loadingHtml = renderToStaticMarkup(
      createElement(LibraryScreen, {
        songs: [],
        personalBests: {},
        loading: true,
        onPlaySong: () => {},
        onEditSong: () => {},
        onGoToGenerate: () => {},
      }),
    );
    const loadingDiv = loadingHtml.match(/<div\b[^>]*>Loading…<\/div>/)?.[0] ?? "";
    expect(loadingDiv, "Missing LibraryScreen Loading… status container").toBeTruthy();
    expect(loadingDiv).toContain('role="status"');
    expect(loadingDiv).toContain('aria-live="polite"');
    expect(loadingDiv).toContain('aria-atomic="true"');
    expect(loadingDiv).not.toContain("aria-busy=");
  });

  it("renders add-your-own-song prompt when there are zero saved user songs", () => {
    const html = renderToStaticMarkup(
      createElement(LibraryScreen, {
        songs: [SAMPLE_SONGS[0]],
        personalBests: {},
        loading: false,
        onPlaySong: () => {},
        onEditSong: () => {},
        onGoToGenerate: () => {},
      }),
    );
    expect(html).toContain("Add your own song");
    expect(html).toContain("My Songs");
  });

  it("renders SongPrepSheet with calm Ready Card, silent DifficultyStepper, Options summary, and Play", () => {
    const html = renderToStaticMarkup(
      createElement(SongPrepSheet, {
        song: SAMPLE_SONGS[1],
        personalBests: {
          "user-1::Hard": {
            bestAccuracy: 99.1,
            bestGrade: "S",
            bestMaxCombo: 210,
            updatedAt: 1,
          },
        },
        defaultScrollSpeed: 1.25,
        defaultScrollDirection: "down",
        onEditSong: () => {},
        onBack: () => {},
        onPlay: () => {},
      }),
    );
    expect(html).toContain("My Saved Track");
    expect(html).toContain("Edit My Saved Track");
    expect(html).toContain("Hard");
    expect(html).toContain("Lv 8");
    expect(html).toContain("6 notes");
    expect(html).toContain("Best S 99.1%");
    expect(html).toContain("Easier difficulty");
    expect(html).toContain("Harder difficulty");
    expect(html).toContain("Options");
    expect(html).toContain("1.25x");
    expect(html).toContain("Down");
    expect(html).toContain(">Play<");
    expect(html).toContain(">Back<");
    expect(html).toContain("border-white/[0.1] bg-[#0B0F17]/80");
    expect(html).not.toContain(">Library<");
    expect(html).toContain("absolute inset-0");
    expect(html).not.toContain("fixed inset-0");
    expect(html).not.toContain("Tap to choose");
    expect(html).not.toContain("uppercase");

    const autoplayPrepHtml = renderToStaticMarkup(
      createElement(SongPrepSheet, {
        song: SAMPLE_SONGS[1],
        personalBests: {},
        defaultScrollSpeed: 1.0,
        defaultScrollDirection: "down",
        initialAutoplay: true,
        onBack: () => {},
        onPlay: () => {},
      }),
    );
    expect(autoplayPrepHtml).toContain(">Autoplay<");
    expect(autoplayPrepHtml).not.toContain(">Watch<");
    expect(autoplayPrepHtml).not.toContain("Watch (Autoplay)");

    const easyPrepHtml = renderToStaticMarkup(
      createElement(SongPrepSheet, {
        song: SAMPLE_SONGS[1],
        personalBests: {},
        defaultScrollSpeed: 1.0,
        defaultScrollDirection: "down",
        initialDifficulty: "Easy",
        onBack: () => {},
        onPlay: () => {},
      }),
    );
    expect(easyPrepHtml).toContain("Easy");
    expect(easyPrepHtml).toContain("Lv 3");
    expect(easyPrepHtml).toContain("4 notes");
    expect(easyPrepHtml).toContain("Not played yet");

    // Starter track Export button reflects idle vs busy exporting state with element-scoped aria-busy, disabled, & cursor parity
    const starterExportIdle = renderToStaticMarkup(
      createElement(SongPrepSheet, {
        song: SAMPLE_SONGS[0],
        personalBests: {},
        defaultScrollSpeed: 1.0,
        defaultScrollDirection: "down",
        exporting: false,
        onExportSong: () => {},
        onBack: () => {},
        onPlay: () => {},
      }),
    );
    const idlePrepExportBtn = starterExportIdle.match(
      /<button\b[^>]*aria-label="Export Cyberpunk Moonlight as StepMania ZIP"[^>]*>(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(idlePrepExportBtn, "Missing idle SongPrepSheet Export button").not.toBeNull();
    expect(idlePrepExportBtn![0]).not.toContain("aria-busy=");
    expect(idlePrepExportBtn![0]).not.toContain('disabled=""');
    expect(idlePrepExportBtn![0]).toContain("disabled:cursor-not-allowed");

    const starterExportBusy = renderToStaticMarkup(
      createElement(SongPrepSheet, {
        song: SAMPLE_SONGS[0],
        personalBests: {},
        defaultScrollSpeed: 1.0,
        defaultScrollDirection: "down",
        exporting: true,
        onExportSong: () => {},
        onBack: () => {},
        onPlay: () => {},
      }),
    );
    const busyPrepExportBtn = starterExportBusy.match(
      /<button\b[^>]*aria-label="Exporting Cyberpunk Moonlight"[^>]*>(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busyPrepExportBtn, "Missing busy SongPrepSheet Export button").not.toBeNull();
    expect(busyPrepExportBtn![0]).toContain('disabled=""');
    expect(busyPrepExportBtn![0]).toContain('aria-busy="true"');
    expect(busyPrepExportBtn![0]).toContain("disabled:cursor-not-allowed");
    expect(busyPrepExportBtn![0]).toContain("Exporting…");
  });

  it("renders SongEditSheet for user song with cover picker, 16px inputs, offset tuner, and actions", () => {
    const html = renderToStaticMarkup(
      createElement(SongEditSheet, {
        song: SAMPLE_SONGS[1],
        personalBests: {
          "user-1::Medium": {
            bestAccuracy: 90,
            bestGrade: "A",
            bestMaxCombo: 40,
            updatedAt: 1,
          },
        },
        onClose: () => {},
        onSave: () => {},
        onExportSong: () => {},
        onResetScores: () => {},
        onDeleteSong: () => {},
      }),
    );
    expect(html).toContain("Edit Song");
    expect(html).toContain("Change Cover");
    expect(html).toContain("text-[16px]");
    expect(html).toContain("Song Title");
    expect(html).toContain("Artist or Subtitle");
    expect(html).toContain("Song Timing");
    expect(html).toContain("+25 ms");
    expect(html).toContain("Save Changes");
    expect(html).toContain("Export Chart (.zip)");
    expect(html).toContain("Reset Best Scores");
    expect(html).toContain("Delete Song");
    expect(html).not.toMatch(/#ff6b84/i);
    expect(html).not.toContain("aria-controls=");
    expect(html).not.toContain("aria-busy=");
    const deleteSongBtn = html.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Delete Song(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(deleteSongBtn, "Missing Delete Song button").not.toBeNull();
    expect(deleteSongBtn![0]).toContain("text-[#FF8FA3]");
    // Live timing readout must live outside the Song Timing <button>
    const timingBtn = html.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Song Timing(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(timingBtn, "Missing Song Timing button").not.toBeNull();
    expect(timingBtn![0]).not.toContain("aria-live=");
    expect(html).toMatch(
      /<span\b[^>]*class="sr-only"[^>]*role="status"[^>]*aria-live="polite"[^>]*aria-atomic="true"[^>]*>Song timing \+25 ms<\/span>/,
    );
    expect(html).not.toContain('id="sc-edit-title"');
    expect(html).not.toContain('id="sc-edit-artist"');
    expect(html).not.toContain('id="sc-song-edit-form"');
    expect(html).not.toContain("encoder delay");
    expect(html).not.toContain("chart file");

    // Expanded Song Timing panel shows live beat-synced Listen toggle + 4-beat bar + −5/Reset/+5 steppers
    const openTimingHtml = renderToStaticMarkup(
      createElement(SongEditSheet, {
        song: SAMPLE_SONGS[1],
        personalBests: {},
        audioOffsetMs: 30,
        initialTimingOpen: true,
        onClose: () => {},
        onSave: () => {},
        onExportSong: () => {},
        onResetScores: () => {},
        onDeleteSong: () => {},
      }),
    );
    expect(openTimingHtml).toContain('aria-expanded="true"');
    const openCtrlMatch = openTimingHtml.match(/aria-controls="([^"]+)"/);
    expect(openCtrlMatch, "Expanded Song Timing missing aria-controls").not.toBeNull();
    expect(openTimingHtml).toContain(`id="${openCtrlMatch![1]}"`);
    expect(openTimingHtml).toContain('aria-label="Listen to song timing"');
    expect(openTimingHtml).toContain(">Listen<");
    expect(openTimingHtml).toContain('role="status" aria-live="polite" aria-atomic="true"');
    expect(openTimingHtml).toContain("−5 ms");
    expect(openTimingHtml).toContain("+5 ms");
    expect(openTimingHtml).not.toContain("encoder delay");

    // When audioUrl is absent, Listen hides cleanly while manual timing steppers remain usable
    const noAudioTimingHtml = renderToStaticMarkup(
      createElement(SongEditSheet, {
        song: { ...SAMPLE_SONGS[1], audioUrl: "" },
        personalBests: {},
        initialTimingOpen: true,
        onClose: () => {},
        onSave: () => {},
        onExportSong: () => {},
        onResetScores: () => {},
        onDeleteSong: () => {},
      }),
    );
    expect(noAudioTimingHtml).not.toContain("Listen to song timing");
    expect(noAudioTimingHtml).toContain("−5 ms");

    // Busy saving & exporting states expose element-scoped disabled="", aria-busy="true", and disabled:cursor-not-allowed
    const busyEditHtml = renderToStaticMarkup(
      createElement(SongEditSheet, {
        song: SAMPLE_SONGS[1],
        personalBests: {
          "user-1::Medium": {
            bestAccuracy: 90,
            bestGrade: "A",
            bestMaxCombo: 40,
            updatedAt: 1,
          },
        },
        saving: true,
        exporting: true,
        onClose: () => {},
        onSave: () => {},
        onExportSong: () => {},
        onResetScores: () => {},
        onDeleteSong: () => {},
      }),
    );
    const busySaveBtn = busyEditHtml.match(
      /<button\b[^>]*type="submit"[^>]*>(?:(?!<\/button>)[\s\S])*?Saving…(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busySaveBtn, "Missing busy Save Changes button").not.toBeNull();
    expect(busySaveBtn![0]).toContain('disabled=""');
    expect(busySaveBtn![0]).toContain('aria-busy="true"');
    expect(busySaveBtn![0]).toContain("disabled:cursor-not-allowed");

    const busyExportBtn = busyEditHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Exporting…(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busyExportBtn, "Missing busy SongEditSheet Export button").not.toBeNull();
    expect(busyExportBtn![0]).toContain('disabled=""');
    expect(busyExportBtn![0]).toContain('aria-busy="true"');
    expect(busyExportBtn![0]).toContain("disabled:cursor-not-allowed");

    const busyCloseBtn = busyEditHtml.match(
      /<button\b[^>]*aria-label="Close"[^>]*>(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busyCloseBtn, "Missing busy Close button").not.toBeNull();
    expect(busyCloseBtn![0]).toContain('disabled=""');
    expect(busyCloseBtn![0]).toContain("disabled:cursor-not-allowed");

    const busyCoverBtn = busyEditHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Change Cover(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busyCoverBtn, "Missing busy Change Cover button").not.toBeNull();
    expect(busyCoverBtn![0]).toContain('disabled=""');
    expect(busyCoverBtn![0]).toContain("disabled:cursor-not-allowed");

    const busyResetBtn = busyEditHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Reset Best Scores(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busyResetBtn, "Missing busy Reset Best Scores button").not.toBeNull();
    expect(busyResetBtn![0]).toContain('disabled=""');
    expect(busyResetBtn![0]).toContain("disabled:cursor-not-allowed");

    const busyDeleteBtn = busyEditHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Delete Song(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busyDeleteBtn, "Missing busy Delete Song button").not.toBeNull();
    expect(busyDeleteBtn![0]).toContain('disabled=""');
    expect(busyDeleteBtn![0]).toContain("disabled:cursor-not-allowed");
  });

  it("renders SongEditSheet for starter track with zero fake/disabled inputs and clean attribution", () => {
    const html = renderToStaticMarkup(
      createElement(SongEditSheet, {
        song: SAMPLE_SONGS[0],
        personalBests: {},
        onClose: () => {},
        onExportSong: () => {},
        onResetScores: () => {},
      }),
    );
    expect(html).toContain("Song Info");
    expect(html).toContain("CC BY 4.0 Sample Attribution");
    expect(html).toContain("Export Chart (.zip)");
    expect(html).not.toContain("<input");
    expect(html).not.toContain("Change Cover");
    expect(html).not.toContain("Save Changes");
    expect(html).not.toContain("Delete Song");
    expect(html).not.toContain("Reset Best Scores");
  });

});
