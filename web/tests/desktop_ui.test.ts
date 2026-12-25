import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  TOKEN_HEADER,
  basename,
  buildAuthHeaders,
  canStartGeneration,
  computeAdjustedOffsetSec,
  formatBytes,
  formatDurationSec,
  formatOffsetMs,
  saveChartToFolder,
  setApiToken,
  startAccelerationSwitch,
  startGenerationJob,
  startQueue,
  withTokenQuery,
} from "../desktop/api";
import { mapGamepadButtonsToLanes } from "../desktop/components/GamepadListener";
import {
  buildRadarPolygonPoints,
  buildRadarVertex,
  clampRadarValue,
} from "../desktop/components/GrooveRadar";
import { formatLoadedPresetLabel } from "../desktop/components/ModelsView";
import {
  WALKTHROUGH_STEPS,
  resolveNextWalkthroughStep,
} from "../desktop/components/WalkthroughOverlay";
import {
  WAVEFORM_BAR_COUNT,
  buildSyntheticPeaks,
  downsampleAudioPeaks,
} from "../desktop/components/WaveformPlayer";
import { ALL_DIFFICULTIES, DEFAULT_PREFS, DEFAULT_SETTINGS } from "../desktop/types";

describe("Desktop API auth and guards", () => {
  afterEach(() => {
    setApiToken(null);
    vi.restoreAllMocks();
  });

  it("attaches X-StepCOVNet-Token header and query token without double-encoding", () => {
    setApiToken("tok-abc+123");
    const headers = buildAuthHeaders({ "Content-Type": "application/json" });
    expect(headers[TOKEN_HEADER]).toBe("tok-abc+123");
    expect(headers["Content-Type"]).toBe("application/json");

    expect(withTokenQuery("/api/media/m1")).toBe("/api/media/m1?token=tok-abc%2B123");
    expect(withTokenQuery("/api/media/m1?download=1")).toBe(
      "/api/media/m1?download=1&token=tok-abc%2B123",
    );
    expect(withTokenQuery("/api/media/m1?token=existing")).toBe(
      "/api/media/m1?token=existing",
    );
    expect(withTokenQuery("blob:http://127.0.0.1/uuid")).toBe(
      "blob:http://127.0.0.1/uuid",
    );
  });

  it("keeps output folder blank by default, optional in Studio, and required for save/queue", async () => {
    expect(DEFAULT_PREFS.remember_output_folder).toBe(false);
    expect(DEFAULT_PREFS.saved_output_dir).toBe("");
    expect(DEFAULT_PREFS.walkthrough_completed).toBe(false);
    expect(DEFAULT_SETTINGS.difficulties).toEqual([...ALL_DIFFICULTIES]);
    expect(canStartGeneration("")).toBe(false);
    expect(canStartGeneration("/tmp/song.mp3")).toBe(true);

    await expect(
      startGenerationJob({ audio_path: "   ", output_dir: "" }),
    ).rejects.toBeInstanceOf(ApiError);
    await expect(saveChartToFolder("c1", "   ")).rejects.toBeInstanceOf(ApiError);
    await expect(
      startQueue({ output_dir: "" }),
    ).rejects.toBeInstanceOf(ApiError);
  });

  it("posts opt-in acceleration switch payload with auth token", async () => {
    setApiToken("tok-gpu");
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          op_id: "op1",
          backend: "cuda",
          status: "relaunching",
          relaunching: true,
          restart_required: false,
          progress: 0.15,
          message: "Switching",
          error: null,
        }),
        { status: 202, headers: { "Content-Type": "application/json" } },
      ),
    );
    const res = await startAccelerationSwitch("cuda");
    expect(res.relaunching).toBe(true);
    expect(fetchSpy).toHaveBeenCalledWith(
      "/api/models/acceleration",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ backend: "cuda" }),
      }),
    );
  });

  it("formats Quick Polish offset math and path helpers accurately", () => {
    expect(computeAdjustedOffsetSec(0, 5)).toBe(0.005);
    expect(computeAdjustedOffsetSec(0.005, -5)).toBe(0);
    expect(computeAdjustedOffsetSec(-0.02, -5)).toBe(-0.025);
    expect(formatOffsetMs(0)).toBe("+0 ms");
    expect(formatOffsetMs(-0.0)).toBe("+0 ms");
    expect(formatOffsetMs(0.015)).toBe("+15 ms");
    expect(formatOffsetMs(-0.012)).toBe("-12 ms");
    expect(basename("C:\\Music\\track.mp3")).toBe("track.mp3");
    expect(basename("/home/user/song.ogg")).toBe("song.ogg");
    expect(formatBytes(0)).toBe("0 MB");
    expect(formatBytes(5 * 1024 * 1024)).toBe("5.0 MB");
    expect(formatBytes(2.5 * 1024 * 1024 * 1024)).toBe("2.50 GB");
    expect(formatDurationSec(125)).toBe("2:05");
    expect(formatLoadedPresetLabel("fast||")).toBe("Fast");
    expect(formatLoadedPresetLabel("champion||")).toBe("Studio Best");
    expect(formatLoadedPresetLabel("default||")).toBe("Fallback");
    expect(formatLoadedPresetLabel("custom|/a.pt|/b.pt")).toBe("Custom");
    expect(formatLoadedPresetLabel(null)).toBe("");
  });
});

describe("Walkthrough progression", () => {
  it("defines 2 crisp onboarding steps targeting track and generate", () => {
    expect(WALKTHROUGH_STEPS).toHaveLength(2);
    expect(WALKTHROUGH_STEPS.map((s) => s.target)).toEqual([
      "track",
      "generate",
    ]);
  });

  it("auto-advances once a track is selected", () => {
    expect(resolveNextWalkthroughStep(0, false)).toBe(0);
    expect(resolveNextWalkthroughStep(0, true)).toBe(1);
    expect(resolveNextWalkthroughStep(1, true)).toBe(1);
  });
});

describe("GrooveRadar geometry", () => {
  it("clamps radar values into [0, 1] and places top vertex vertically above center", () => {
    expect(clampRadarValue(-0.5)).toBe(0);
    expect(clampRadarValue(1.4)).toBe(1);
    expect(clampRadarValue(Number.NaN)).toBe(0);

    const top = buildRadarVertex(0, 5, 100, 100, 50);
    expect(top.x).toBe(100);
    expect(top.y).toBe(50);

    const polygon = buildRadarPolygonPoints(
      { stream: 1, voltage: 0.5, air: 0, freeze: 0.8, chaos: 0.25 },
      100,
      100,
      50,
    );
    const pts = polygon.split(" ");
    expect(pts).toHaveLength(5);
    expect(pts[0]).toBe("100,50");
  });
});

describe("Waveform peaks and USB dance pad mapping", () => {
  it("generates deterministic synthetic peaks and downsamples audio buffers", () => {
    const a = buildSyntheticPeaks("song-a", WAVEFORM_BAR_COUNT);
    const b = buildSyntheticPeaks("song-a", WAVEFORM_BAR_COUNT);
    expect(a).toEqual(b);
    expect(a).toHaveLength(WAVEFORM_BAR_COUNT);
    expect(a.every((v) => v >= 0.14 && v <= 1)).toBe(true);

    const samples = new Float32Array(400);
    for (let i = 0; i < samples.length; i++) {
      samples[i] = i >= 200 ? 0.8 : 0.2;
    }
    const down = downsampleAudioPeaks(samples, 4);
    expect(down).toHaveLength(4);
    expect(down[0]).toBeCloseTo(0.25, 2);
    expect(down[3]).toBeCloseTo(1, 2);
  });

  it("maps standard D-pad, face buttons, and axes to DDR lanes", () => {
    const dpad = Array.from({ length: 16 }, () => ({ pressed: false }));
    dpad[14].pressed = true;
    dpad[15].pressed = true;
    expect(mapGamepadButtonsToLanes(dpad)).toEqual([true, false, false, true]);

    const face = [
      { pressed: true },
      { pressed: false },
      { pressed: false },
      { pressed: true },
    ];
    expect(mapGamepadButtonsToLanes(face)).toEqual([false, true, true, false]);

    expect(mapGamepadButtonsToLanes([], [-1, 1])).toEqual([true, true, false, false]);
  });
});
