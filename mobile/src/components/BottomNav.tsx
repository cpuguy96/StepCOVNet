import type { TabId } from "../types/song";
import { GenerateIcon, LibraryIcon, SettingsIcon } from "./Icons";

export interface BottomNavProps {
  activeTab: TabId;
  hasPendingJob?: boolean;
  onSelectTab: (tab: TabId) => void;
}

const TABS: ReadonlyArray<{ id: TabId; label: string }> = [
  { id: "library", label: "Library" },
  { id: "generate", label: "Generate" },
  { id: "settings", label: "Settings" },
];

export function BottomNav({
  activeTab,
  hasPendingJob = false,
  onSelectTab,
}: BottomNavProps) {
  return (
    <nav
      aria-label="Primary navigation"
      className="shrink-0 bg-[#090C14]/95 border-t border-white/[0.09] backdrop-blur-md pb-safe-nav"
    >
      <div className="grid grid-cols-3 max-w-lg mx-auto px-2 pt-1.5">
        {TABS.map((tab) => {
          const active = tab.id === activeTab;
          return (
            <button
              key={tab.id}
              type="button"
              aria-current={active ? "page" : undefined}
              onClick={() => onSelectTab(tab.id)}
              className={`relative min-h-[48px] rounded-xl flex flex-col items-center justify-center gap-1 text-[12px] font-medium transition cursor-pointer ${
                active
                  ? "text-[#38BDF8] bg-[#38BDF8]/10"
                  : "text-[#94A3B8] active:bg-white/[0.05]"
              }`}
            >
              <span className="relative">
                {tab.id === "library" && <LibraryIcon active={active} />}
                {tab.id === "generate" && <GenerateIcon active={active} />}
                {tab.id === "settings" && <SettingsIcon active={active} />}
                {tab.id === "generate" && hasPendingJob && (
                  <span
                    aria-label="Generation in progress"
                    className="absolute -top-0.5 -right-1 w-2 h-2 rounded-full bg-[#38BDF8]"
                  />
                )}
              </span>
              <span>{tab.label}</span>
            </button>
          );
        })}
      </div>
    </nav>
  );
}
