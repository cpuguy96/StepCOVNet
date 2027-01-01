import fs from "node:fs";
import path from "node:path";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import {
  AudioSyncModal,
  isAudioElementPlayable,
} from "../src/components/AudioSyncModal";
import {
  CALIBRATION_BEAT_SEC,
  CALIBRATION_BPM,
  buildMetronomeWavBytes,
  computeCalibratedOffsetMs,
  computeVisualBeatPulse,
  createMetronomeWavBlob,
  wrapBeatPhaseErrorMs,
} from "../src/services/audioSyncCalibrator";

describe("audioSyncCalibrator", () => {
  it("computes signed nearest-beat phase error matching Bluetooth latency sign convention", () => {
    expect(CALIBRATION_BPM).toBe(96);
    expect(CALIBRATION_BEAT_SEC).toBeCloseTo(0.625, 6);

    // Exact beat -> 0 ms
    expect(wrapBeatPhaseErrorMs(0.625)).toBeCloseTo(0, 6);
    expect(wrapBeatPhaseErrorMs(1.25)).toBeCloseTo(0, 6);

    // Bluetooth +160 ms audio lag -> tap lands 160 ms after scheduled beat -> +160 ms
    expect(wrapBeatPhaseErrorMs(0.625 + 0.16)).toBeCloseTo(160, 4);
    expect(wrapBeatPhaseErrorMs(1.875 + 0.24)).toBeCloseTo(240, 4);

    // Early tap (-45 ms) -> -45 ms
    expect(wrapBeatPhaseErrorMs(1.25 - 0.045)).toBeCloseTo(-45, 4);

    // Invalid inputs sanitize cleanly to 0
    expect(wrapBeatPhaseErrorMs(Number.NaN)).toBe(0);
    expect(wrapBeatPhaseErrorMs(1.0, 0)).toBe(0);
  });

  it("drops warmup taps & outliers, snaps to 5ms steps, and clamps to [-250, +250]", () => {
    expect(computeCalibratedOffsetMs([0.625, 1.25])).toBeNull();

    // 2 wild warmup taps + 6 steady taps at +160 ms (with 1 wild outlier at +280 ms)
    const btTaps = [
      0.625 + 0.02, // warmup 1 (dropped)
      1.25 + 0.29, // warmup 2 (dropped)
      1.875 + 0.158,
      2.5 + 0.161,
      3.125 + 0.28, // high outlier (trimmed)
      3.75 + 0.159,
      4.375 + 0.162,
      5.0 + 0.11, // low outlier (trimmed)
    ];
    expect(computeCalibratedOffsetMs(btTaps)).toBe(160);

    // Early taps (-43 ms average -> snapped to -45 ms)
    const earlyTaps = [
      0.625,
      1.25,
      1.875 - 0.044,
      2.5 - 0.043,
      3.125 - 0.045,
      3.75 - 0.042,
      4.375 - 0.044,
      5.0 - 0.043,
    ];
    expect(computeCalibratedOffsetMs(earlyTaps)).toBe(-45);

    // Extreme late delay (+300 ms within half-beat 312.5 ms) clamps safely to +250 ms
    const extremeLate = [1, 2, 3, 4, 5, 6, 7, 8].map((b) => b * 0.625 + 0.3);
    expect(computeCalibratedOffsetMs(extremeLate)).toBe(250);
  });

  it("aligns live preview visual beat pulse with applyAudioOffsetSec", () => {
    // At offset +160 ms, visual pulse peaks when raw <audio> time is beat + 0.160s
    expect(computeVisualBeatPulse(0.625 + 0.16, 160)).toBeCloseTo(1, 3);
    expect(computeVisualBeatPulse(0.625 + 0.16 + 0.07, 160)).toBeGreaterThan(0.2);
    expect(computeVisualBeatPulse(0.625 + 0.16 + 0.25, 160)).toBe(0);
    expect(computeVisualBeatPulse(Number.NaN, 0)).toBe(0);
  });

  it("synthesizes a valid loopable 16-bit PCM WAV metronome for HTMLAudioElement", () => {
    const wav = buildMetronomeWavBytes({ bpm: 96, beats: 4, sampleRate: 22050 });
    const header = String.fromCharCode(...wav.slice(0, 4), ...wav.slice(8, 12));
    expect(header).toBe("RIFFWAVE");
    const expectedBeatSamples = Math.round((60 / 96) * 22050);
    expect(wav.byteLength).toBe(44 + expectedBeatSamples * 4 * 2);

    // Verify non-zero percussive transient right after beat 0
    const view = new DataView(wav.buffer);
    let peak = 0;
    for (let i = 0; i < 300; i++) {
      peak = Math.max(peak, Math.abs(view.getInt16(44 + i * 2, true)));
    }
    expect(peak).toBeGreaterThan(15000);

    const blob = createMetronomeWavBlob();
    expect(blob.type).toBe("audio/wav");
    expect(blob.size).toBe(wav.byteLength);
  });

  it("renders AudioSyncModal with tactile Back button, Start CTA, and zero raw sliders or sign-math jargon", () => {
    const html = renderToStaticMarkup(
      createElement(AudioSyncModal, {
        currentOffsetMs: 145,
        hapticsEnabled: true,
        onSave: () => {},
        onClose: () => {},
      }),
    );
    expect(html).toContain('role="dialog"');
    expect(html).toContain("Audio Sync");
    expect(html).toContain("+145 ms");
    expect(html).toContain(">Start<");
    expect(html).toContain("Adjust manually");
    expect(html).toContain("border-white/[0.1]");
    expect(html).toContain(">Back<");
    expect(html).not.toContain('type="range"');
    expect(html).not.toMatch(/Positive values|latency/i);
  });

  it("gates calibration taps on active audio playback, keyboard activation, and Back/Escape dismissal", () => {
    expect(isAudioElementPlayable(null)).toBe(false);
    expect(
      isAudioElementPlayable({ paused: true, ended: false, readyState: 4 }),
    ).toBe(false);
    expect(
      isAudioElementPlayable({ paused: false, ended: true, readyState: 4 }),
    ).toBe(false);
    expect(
      isAudioElementPlayable({ paused: false, ended: false, readyState: 1 }),
    ).toBe(false);
    expect(
      isAudioElementPlayable({ paused: false, ended: false, readyState: 2 }),
    ).toBe(true);

    const modalSrc = fs.readFileSync(
      path.resolve(import.meta.dirname, "..", "src", "components", "AudioSyncModal.tsx"),
      "utf-8",
    );
    const cleanedModalSrc = modalSrc
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .replace(/^\s*\/\/.*$/gm, "");
    expect(cleanedModalSrc).toContain(
      "if (!isAudioElementPlayable(audio) || audioErrorRef.current) return;",
    );
    expect(cleanedModalSrc).toMatch(
      /useBackHandler\(\s*BACK_PRIORITY\.MODAL,[\s\S]{0,120}?handleClose\(\)/,
    );
    expect(cleanedModalSrc).toContain("if (e.detail === 0) recordTap()");
    expect(modalSrc).toMatch(/>\s*Retry\s*<\/button>/);
    expect(modalSrc).toContain("audio.load();");
  });
});
