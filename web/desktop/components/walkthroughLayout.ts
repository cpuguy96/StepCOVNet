export type WalkthroughStep = 0 | 1 | 2 | 3;

export type WalkthroughTargetId = "track" | "options" | "generate" | "stage";

export interface WalkthroughStepDef {
  id: WalkthroughStep;
  target: WalkthroughTargetId;
  title: string;
  hint: string;
  emptyTrackHint?: string;
  readyTitle?: string;
  readyHint?: string;
  loadedStageHint?: string;
}

export const WALKTHROUGH_STEPS: ReadonlyArray<WalkthroughStepDef> = [
  {
    id: 0,
    target: "track",
    title: "Pick a song",
    hint: "Drop an audio file onto the stage or click Browse to load a track.",
    readyTitle: "Current song",
    readyHint:
      "Your open chart appears here. Switch to the Generate tab anytime to load a new song or adjust settings.",
  },
  {
    id: 1,
    target: "options",
    title: "Choose difficulties & quality",
    hint: "Toggle difficulties and pick Fast for quicker charts or Best for highest quality.",
  },
  {
    id: 2,
    target: "generate",
    title: "Generate your chart",
    hint: "Press Generate to build your chart, then preview, play, and save it on the right.",
    emptyTrackHint:
      "Once a song is loaded, press Generate to build your chart, then preview, play, and save it on the right.",
  },
  {
    id: 3,
    target: "stage",
    title: "Preview, play & save",
    hint: "After generating, your chart opens right here: Watch or Play Along (D F J K), customize timing or artwork in Edit Info, then Save a song folder or export a .ZIP.",
    loadedStageHint:
      "Once generation finishes, your chart opens right here: Watch or Play Along (D F J K), customize timing or artwork in Edit Info, then Save a song folder or export a .ZIP.",
    readyTitle: "Play, edit & save",
    readyHint:
      "Preview or Play Along right here, customize timing offset or artwork in Edit Info, then Save a playable song folder or export a .ZIP.",
  },
];

export function resolveWalkthroughStepCopy(
  step: WalkthroughStepDef,
  state: { hasTrack: boolean; hasChart: boolean },
): { title: string; hint: string } {
  if (step.target === "track" && state.hasChart) {
    return {
      title: step.readyTitle ?? step.title,
      hint: step.readyHint ?? step.hint,
    };
  }
  if (step.target === "generate" && !state.hasTrack && step.emptyTrackHint) {
    return { title: step.title, hint: step.emptyTrackHint };
  }
  if (step.target === "stage") {
    if (state.hasChart) {
      return {
        title: step.readyTitle ?? step.title,
        hint: step.readyHint ?? step.hint,
      };
    }
    if (state.hasTrack && step.loadedStageHint) {
      return { title: step.title, hint: step.loadedStageHint };
    }
  }
  return { title: step.title, hint: step.hint };
}

export interface SpotlightRect {
  top: number;
  left: number;
  width: number;
  height: number;
  right: number;
  bottom: number;
}

export type PopoverSide = "right" | "left" | "top" | "bottom" | "center";

export interface PopoverPlacement {
  side: PopoverSide;
  top: number;
  left: number;
  width: number;
  arrowOffset: number;
}

export const SPOTLIGHT_PAD_PX = 8;
export const POPOVER_WIDTH_PX = 316;
const COMPACT_SIDE_MIN_WIDTH_PX = 248;
export const POPOVER_HEIGHT_EST_PX = 168;
const POPOVER_GAP_PX = 16;
const VIEWPORT_MARGIN_PX = 14;

export function resolveNextWalkthroughStep(
  currentStep: WalkthroughStep,
  hasTrack: boolean,
  prevHasTrack: boolean = false,
): WalkthroughStep {
  if (currentStep === 0 && hasTrack && !prevHasTrack) {
    return 1;
  }
  return currentStep;
}

export function resolvePreviousWalkthroughStep(
  currentStep: WalkthroughStep,
): WalkthroughStep {
  return currentStep > 0 ? ((currentStep - 1) as WalkthroughStep) : 0;
}

export function clampSpotlightRect(
  raw: { top: number; left: number; width: number; height: number },
  viewport: { width: number; height: number },
  pad: number = SPOTLIGHT_PAD_PX,
): SpotlightRect {
  const minX = 4;
  const minY = 4;
  const maxX = Math.max(minX + 1, viewport.width - 4);
  const maxY = Math.max(minY + 1, viewport.height - 4);
  const left = Math.max(minX, Math.min(raw.left - pad, maxX - 1));
  const top = Math.max(minY, Math.min(raw.top - pad, maxY - 1));
  const right = Math.max(left + 1, Math.min(raw.left + raw.width + pad, maxX));
  const bottom = Math.max(top + 1, Math.min(raw.top + raw.height + pad, maxY));
  return {
    top,
    left,
    width: right - left,
    height: bottom - top,
    right,
    bottom,
  };
}

export function computePopoverPlacement(
  spot: SpotlightRect | null,
  viewport: { width: number; height: number },
  popover: { width: number; height: number } = {
    width: POPOVER_WIDTH_PX,
    height: POPOVER_HEIGHT_EST_PX,
  },
): PopoverPlacement {
  const maxViewportW = Math.max(0, viewport.width - VIEWPORT_MARGIN_PX * 2);
  const popW =
    maxViewportW > 0
      ? Math.min(popover.width, maxViewportW)
      : Math.min(popover.width, Math.max(0, viewport.width));
  const popH = popover.height;
  const clampX = (x: number) =>
    Math.max(VIEWPORT_MARGIN_PX, Math.min(x, viewport.width - popW - VIEWPORT_MARGIN_PX));
  const clampY = (y: number) =>
    Math.max(VIEWPORT_MARGIN_PX, Math.min(y, viewport.height - popH - VIEWPORT_MARGIN_PX));
  const clampArrow = (offset: number, span: number) => {
    const pad = Math.min(22, Math.floor(span / 2));
    return Math.max(pad, Math.min(offset, span - pad));
  };

  if (!spot) {
    return {
      side: "center",
      top: clampY((viewport.height - popH) / 2),
      left: clampX((viewport.width - popW) / 2),
      width: popW,
      arrowOffset: 0,
    };
  }

  const spotCenterX = spot.left + spot.width / 2;
  const spotCenterY = spot.top + spot.height / 2;
  const spaceRight = viewport.width - spot.right - VIEWPORT_MARGIN_PX;
  const spaceLeft = spot.left - VIEWPORT_MARGIN_PX;
  const spaceTop = spot.top - VIEWPORT_MARGIN_PX;
  const spaceBottom = viewport.height - spot.bottom - VIEWPORT_MARGIN_PX;

  if (spaceRight >= popW + POPOVER_GAP_PX) {
    const left = spot.right + POPOVER_GAP_PX;
    const top = clampY(spotCenterY - popH / 2);
    return {
      side: "right",
      top,
      left,
      width: popW,
      arrowOffset: clampArrow(spotCenterY - top, popH),
    };
  }

  if (spaceLeft >= popW + POPOVER_GAP_PX) {
    const left = spot.left - POPOVER_GAP_PX - popW;
    const top = clampY(spotCenterY - popH / 2);
    return {
      side: "left",
      top,
      left,
      width: popW,
      arrowOffset: clampArrow(spotCenterY - top, popH),
    };
  }

  if (spaceTop >= popH + POPOVER_GAP_PX) {
    const top = spot.top - POPOVER_GAP_PX - popH;
    const left = clampX(spotCenterX - popW / 2);
    return {
      side: "top",
      top,
      left,
      width: popW,
      arrowOffset: clampArrow(spotCenterX - left, popW),
    };
  }

  if (spaceBottom >= popH + POPOVER_GAP_PX) {
    const top = spot.bottom + POPOVER_GAP_PX;
    const left = clampX(spotCenterX - popW / 2);
    return {
      side: "bottom",
      top,
      left,
      width: popW,
      arrowOffset: clampArrow(spotCenterX - left, popW),
    };
  }

  // Prefer a narrower side card over overlapping the spotlighted stage at minimum desktop widths (e.g. 940×640).
  const compactSideMin = Math.min(popW, COMPACT_SIDE_MIN_WIDTH_PX);
  if (spaceRight >= compactSideMin + POPOVER_GAP_PX) {
    const width = Math.min(popW, Math.floor(spaceRight - POPOVER_GAP_PX));
    const left = spot.right + POPOVER_GAP_PX;
    const top = clampY(spotCenterY - popH / 2);
    return {
      side: "right",
      top,
      left,
      width,
      arrowOffset: clampArrow(spotCenterY - top, popH),
    };
  }

  if (spaceLeft >= compactSideMin + POPOVER_GAP_PX) {
    const width = Math.min(popW, Math.floor(spaceLeft - POPOVER_GAP_PX));
    const left = spot.left - POPOVER_GAP_PX - width;
    const top = clampY(spotCenterY - popH / 2);
    return {
      side: "left",
      top,
      left,
      width,
      arrowOffset: clampArrow(spotCenterY - top, popH),
    };
  }

  return {
    side: "center",
    top: clampY(viewport.height - popH - 28),
    left: clampX((viewport.width - popW) / 2),
    width: popW,
    arrowOffset: 0,
  };
}

export function formatWalkthroughAnnouncement(
  stepIndex: number,
  totalSteps: number,
  copy: { title: string; hint: string },
): string {
  return `Walkthrough step ${stepIndex + 1} of ${totalSteps}: ${copy.title}. ${copy.hint}`;
}

export function restoreFocusIfSafe(
  prev: HTMLElement | null,
  boundary: HTMLElement | null,
): void {
  if (!prev || !prev.isConnected || typeof document === "undefined") return;
  if (
    prev.closest("[inert]") ||
    prev.hasAttribute("disabled") ||
    prev.matches?.(":disabled") ||
    prev.getAttribute("aria-disabled") === "true" ||
    prev.getClientRects().length === 0
  ) {
    return;
  }
  const cur = document.activeElement;
  const focusInsideOrLost =
    cur === null ||
    cur === document.body ||
    cur === document.documentElement ||
    Boolean(boundary?.contains(cur));
  if (focusInsideOrLost) {
    prev.focus({ preventScroll: true });
  }
}
