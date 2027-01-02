import type { TabId } from "../types/song";
import { GenerateIcon, LibraryIcon, SettingsIcon } from "./Icons";

export interface BottomNavProps {
  activeTab: TabId;
  hasPendingJob?: boolean;
  onSelectTab: (tab: TabId) => void;
  onPreloadTab?: (tab: TabId) => void;
}

const TABS: ReadonlyArray<{ id: TabId; label: string }> = [
  { id: "library", label: "Library" },
  { id: "generate", label: "Add Song" },
  { id: "settings", label: "Settings" },
];

export function BottomNav({
  activeTab,
  hasPendingJob = false,
  onSelectTab,
  onPreloadTab,
}: BottomNavProps) {
  return (
    <nav
      aria-label="Primary navigation"
      className="shrink-0 bg-[#080C14]/90 border-t border-white/[0.08] backdrop-blur-xl pb-safe-nav"
    >
      <div className="grid grid-cols-3 gap-1 max-w-lg mx-auto px-3 pt-2">
        {TABS.map((tab) => {
          const active = tab.id === activeTab;
          const preload =
            !active && onPreloadTab ? () => onPreloadTab(tab.id) : undefined;
          return (
            <button
              key={tab.id}
              type="button"
              aria-current={active ? "page" : undefined}
              onClick={() => onSelectTab(tab.id)}
              onMouseEnter={preload}
              onFocus={preload}
              onTouchStart={preload}
              className={`relative min-h-[48px] rounded-2xl border flex flex-col items-center justify-center gap-0.5 text-[12px] font-medium transition-colors duration-100 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                active
                  ? "text-[#F8FAFC] bg-[#1E293B] border-white/[0.14]"
                  : "border-transparent text-[#94A3B8] hover:text-[#CBD5E1] active:bg-white/[0.05]"
              }`}
            >
              <span
                className={`relative flex items-center justify-center ${
                  active ? "text-[#F8FAFC]" : "text-current"
                }`}
              >
                {tab.id === "library" && <LibraryIcon active={active} />}
                {tab.id === "generate" && <GenerateIcon active={active} />}
                {tab.id === "settings" && <SettingsIcon active={active} />}
                {tab.id === "generate" && hasPendingJob && (
                  <span
                    aria-hidden="true"
                    className="absolute -top-0.5 -right-1.5 w-2 h-2 rounded-full bg-[#38BDF8] ring-2 ring-[#080C14]"
                  />
                )}
              </span>
              <span className="leading-tight">
                {tab.label}
                {tab.id === "generate" && hasPendingJob && (
                  <span className="sr-only"> (Generation in progress)</span>
                )}
              </span>
            </button>
          );
        })}
      </div>
    </nav>
  );
}
