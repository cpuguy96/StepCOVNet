import { useEffect } from "react";

export type WalkthroughStep = 0 | 1;

export interface WalkthroughStepDef {
  id: WalkthroughStep;
  target: "track" | "generate";
  title: string;
  hint: string;
}

export const WALKTHROUGH_STEPS: ReadonlyArray<WalkthroughStepDef> = [
  {
    id: 0,
    target: "track",
    title: "Pick a song",
    hint: "Drop audio or choose a file",
  },
  {
    id: 1,
    target: "generate",
    title: "Generate & play",
    hint: "Preview here, save when ready",
  },
];

export function resolveNextWalkthroughStep(
  currentStep: WalkthroughStep,
  hasTrack: boolean,
): WalkthroughStep {
  if (currentStep === 0 && hasTrack) {
    return 1;
  }
  return currentStep;
}

export interface WalkthroughOverlayProps {
  open: boolean;
  step: WalkthroughStep;
  hasTrack: boolean;
  onStepChange: (next: WalkthroughStep) => void;
  onComplete: () => void;
}

export function WalkthroughOverlay({
  open,
  step,
  hasTrack,
  onStepChange,
  onComplete,
}: WalkthroughOverlayProps) {
  useEffect(() => {
    if (!open) return;
    const next = resolveNextWalkthroughStep(step, hasTrack);
    if (next !== step) {
      onStepChange(next);
    }
  }, [open, step, hasTrack, onStepChange]);

  if (!open) return null;
  const active = WALKTHROUGH_STEPS[step];
  const isLast = step === 1;

  return (
    <aside
      aria-label="Get started walkthrough"
      className="fixed bottom-5 right-5 z-40 w-[308px] rounded-2xl bg-[#0C1019]/95 backdrop-blur-md border border-[#38BDF8]/40 shadow-[0_16px_48px_rgba(0,0,0,0.65)] p-3.5 space-y-3"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          {WALKTHROUGH_STEPS.map((item) => {
            const done = item.id === 0 && hasTrack;
            const current = item.id === step;
            return (
              <button
                key={item.id}
                type="button"
                aria-label={`Step ${item.id + 1}: ${item.title}`}
                onClick={() => onStepChange(item.id)}
                className={
                  current
                    ? "h-1.5 w-6 rounded-full bg-[#38BDF8] transition-all cursor-pointer"
                    : done
                      ? "h-1.5 w-3.5 rounded-full bg-[#10B981] transition-all cursor-pointer"
                      : "h-1.5 w-3.5 rounded-full bg-white/15 hover:bg-white/30 transition-all cursor-pointer"
                }
              />
            );
          })}
        </div>
        <span className="sc-mono text-xs text-[#94A3B8]">
          {step + 1} / 2
        </span>
      </div>

      <div className="space-y-0.5">
        <div className="text-sm font-semibold text-[#F8FAFC]">{active.title}</div>
        <div className="text-xs text-[#94A3B8]">{active.hint}</div>
      </div>

      <div className="flex items-center justify-between gap-2 pt-0.5">
        <button
          type="button"
          onClick={onComplete}
          className="text-xs text-[#94A3B8] hover:text-[#F8FAFC] px-2 py-1.5 rounded-lg cursor-pointer transition"
        >
          Skip
        </button>
        <button
          type="button"
          onClick={() => {
            if (isLast) {
              onComplete();
            } else {
              onStepChange((step + 1) as WalkthroughStep);
            }
          }}
          className="btn-accent text-xs font-semibold px-3.5 py-1.5 rounded-lg cursor-pointer"
        >
          {isLast ? "Done" : "Next"}
        </button>
      </div>
    </aside>
  );
}
