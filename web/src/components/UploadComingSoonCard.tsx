export interface UploadComingSoonCardProps {
  onBackToStudio?: () => void;
}

/**
 * Lightweight static notice shown while browser audio upload is coming soon.
 * Shared by StudioWidget (zero-flash instant render) and LiveGenerator (disabled prop).
 */
export function UploadComingSoonCard({
  onBackToStudio,
}: UploadComingSoonCardProps) {
  return (
    <div className="rounded-2xl border border-white/[0.1] bg-[#06080C]/90 px-6 py-8 sm:py-10 text-center space-y-5">
      <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/[0.05] border border-white/[0.12] text-xs sc-mono font-medium text-[#CBD5E1]">
        <span
          className="w-1.5 h-1.5 rounded-full bg-[#94A3B8]"
          aria-hidden="true"
        />
        <span>Coming Soon</span>
      </div>

      <div className="space-y-2 max-w-md mx-auto">
        <h2 className="sc-display text-xl sm:text-2xl font-bold tracking-[-0.02em] text-[#F8FAFC]">
          Browser song upload is coming soon
        </h2>
        <p className="text-sm text-[#CBD5E1] leading-relaxed">
          Browser song upload is not live yet. Make charts for any of your own
          songs right now with the free offline desktop app, Google Colab, or
          the CLI.
        </p>
      </div>

      <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1 text-sm">
        <a
          href="/download"
          className="btn-accent min-h-[44px] lg:min-h-0 px-4 py-2.5 rounded-xl font-semibold inline-flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#06080C]"
        >
          Download Desktop App
        </a>
        <a
          href="https://colab.research.google.com/github/cpuguy96/StepCOVNet/blob/master/notebooks/generate_charts_colab.ipynb"
          target="_blank"
          rel="noopener noreferrer"
          className="min-h-[44px] lg:min-h-0 px-4 py-2.5 rounded-xl bg-white/[0.05] border border-white/[0.14] text-[#F8FAFC] hover:bg-white/[0.09] hover:border-white/25 font-semibold inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          Open in Google Colab
        </a>
      </div>

      {onBackToStudio && (
        <div className="pt-4 border-t border-white/[0.07] text-xs text-[#94A3B8]">
          Want to test chart quality first?{" "}
          <button
            type="button"
            onClick={onBackToStudio}
            className="min-h-[44px] lg:min-h-0 inline-flex items-center text-[#CBD5E1] hover:text-[#F8FAFC] underline decoration-white/30 hover:decoration-white/60 underline-offset-4 font-medium cursor-pointer transition rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            Play sample tracks
          </button>
        </div>
      )}
    </div>
  );
}
