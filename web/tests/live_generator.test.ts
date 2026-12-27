import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import LiveGenerator, {
  canAcceptUpload,
  getDropzoneUiState,
} from "../src/components/LiveGenerator";

describe("LiveGenerator upload lock while generating", () => {
  it("blocks new uploads whenever busy or inFlight is true", () => {
    expect(canAcceptUpload(false, false)).toBe(true);
    expect(canAcceptUpload(true, false)).toBe(false);
    expect(canAcceptUpload(false, true)).toBe(false);
    expect(canAcceptUpload(true, true)).toBe(false);
  });

  it("disables dropzone affordances and switches copy while busy", () => {
    const idle = getDropzoneUiState(false);
    expect(idle.ariaDisabled).toBe(false);
    expect(idle.tabIndex).toBe(0);
    expect(idle.headline).toBe("Drop your song here");
    expect(idle.ctaLabel).toBe("Choose Audio File");

    const busy = getDropzoneUiState(true);
    expect(busy.ariaDisabled).toBe(true);
    expect(busy.tabIndex).toBe(-1);
    expect(busy.headline).toContain("Generating");
    expect(busy.subtext).toContain("Cancel");
    expect(busy.ctaLabel).toBe("Generating…");
  });

  it("renders enabled dropzone when idle and coming-soon gate when disabled", () => {
    const idleHtml = renderToStaticMarkup(
      createElement(LiveGenerator, { onGenerated: () => {} }),
    );
    expect(idleHtml).toContain('aria-disabled="false"');
    expect(idleHtml).toContain("Choose Audio File");

    const disabledHtml = renderToStaticMarkup(
      createElement(LiveGenerator, { disabled: true, onGenerated: () => {} }),
    );
    expect(disabledHtml).toContain("coming soon");
  });
});

