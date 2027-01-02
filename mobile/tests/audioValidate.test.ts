import { describe, expect, it } from "vitest";
import {
  MAX_AUDIO_BYTES,
  MAX_AUDIO_DURATION_SEC,
  detectAudioFormatByMagicBytes,
  formatBytes,
  titleFromFilename,
  validateAudioCandidate,
} from "../src/services/audioValidate";

describe("audioValidate", () => {
  it("detects supported formats from magic bytes", () => {
    // MP3 ID3
    expect(detectAudioFormatByMagicBytes(new Uint8Array([0x49, 0x44, 0x33, 0x04]))).toBe("mp3");
    // MP3 MPEG frame sync
    expect(detectAudioFormatByMagicBytes(new Uint8Array([0xff, 0xfb, 0x90, 0x00]))).toBe("mp3");
    // WAV RIFF....WAVE
    expect(
      detectAudioFormatByMagicBytes(
        new Uint8Array([0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x41, 0x56, 0x45]),
      ),
    ).toBe("wav");
    // FLAC
    expect(detectAudioFormatByMagicBytes(new Uint8Array([0x66, 0x4c, 0x61, 0x43]))).toBe("flac");
    // OGG
    expect(detectAudioFormatByMagicBytes(new Uint8Array([0x4f, 0x67, 0x67, 0x53]))).toBe("ogg");
    // M4A ftyp
    expect(
      detectAudioFormatByMagicBytes(
        new Uint8Array([0, 0, 0, 0x20, 0x66, 0x74, 0x79, 0x70]),
      ),
    ).toBe("m4a");
    // Non-audio spoofed PNG
    expect(
      detectAudioFormatByMagicBytes(
        new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
      ),
    ).toBeNull();
  });

  it("rejects invalid extension, empty file, oversize, spoofed magic, and over-duration", () => {
    const extRes = validateAudioCandidate({ filename: "track.exe", sizeBytes: 100 });
    expect(extRes.ok).toBe(false);
    expect(extRes.error).toBe("Choose an MP3, M4A, WAV, FLAC, or OGG song.");
    const emptyRes = validateAudioCandidate({ filename: "track.mp3", sizeBytes: 0 });
    expect(emptyRes.ok).toBe(false);
    expect(emptyRes.error).toBe("This file is empty. Choose another song.");
    const oversizeRes = validateAudioCandidate({ filename: "track.mp3", sizeBytes: MAX_AUDIO_BYTES + 1 });
    expect(oversizeRes.ok).toBe(false);
    expect(oversizeRes.error).toBe("This song is over 25 MB. Choose a smaller file.");
    const spoofedRes = validateAudioCandidate({
      filename: "fake.mp3",
      sizeBytes: 1024,
      headerBytes: new Uint8Array([0x25, 0x50, 0x44, 0x46]), // %PDF
    });
    expect(spoofedRes.ok).toBe(false);
    expect(spoofedRes.error).toBe(
      "We couldn't read this audio file. Choose an MP3, M4A, WAV, FLAC, or OGG song.",
    );
    const longRes = validateAudioCandidate({
      filename: "long.ogg",
      sizeBytes: 1024,
      headerBytes: new Uint8Array([0x4f, 0x67, 0x67, 0x53]),
      durationSec: MAX_AUDIO_DURATION_SEC + 1,
    });
    expect(longRes.ok).toBe(false);
    expect(longRes.error).toBe("Choose a song that's 6 minutes or shorter.");
  });

  it("accepts valid audio candidates and formats labels cleanly", () => {
    const res = validateAudioCandidate({
      filename: "night_drive-mix.mp3",
      sizeBytes: 2 * 1024 * 1024,
      headerBytes: new Uint8Array([0x49, 0x44, 0x33, 0x03]),
      durationSec: 185,
    });
    expect(res).toEqual({ ok: true, ext: "mp3", detectedFormat: "mp3" });
    expect(titleFromFilename("night_drive-mix.mp3")).toBe("night drive mix");
    expect(titleFromFilename("/storage/emulated/0/Music/Neon_Pulse-Remix.flac")).toBe(
      "Neon Pulse Remix",
    );
    expect(titleFromFilename("C:\\Users\\Player\\Music\\boss_theme.wav")).toBe("boss theme");
    expect(titleFromFilename("01: Intro - Mix.mp3")).toBe("01: Intro Mix");
    expect(titleFromFilename("///")).toBe("Untitled Song");
    expect(titleFromFilename(".mp3")).toBe("Untitled Song");
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(1536)).toBe("1.5 KB");
    expect(formatBytes(3 * 1024 * 1024)).toBe("3.0 MB");
  });
});
