import { copyTextWithFallback } from "../lib/clipboard";

interface LightboxItem {
  src: string;
  title: string;
  caption: string;
  alt: string;
  theme?: "light" | "dark";
}

const initializedDocs = new WeakSet<Document>();

export function initPaperPage(): void {
  if (typeof document === "undefined" || initializedDocs.has(document)) {
    return;
  }
  initializedDocs.add(document);

  const btn = document.getElementById("copy-bibtex-btn");
  const copyBibIcon = document.getElementById("copy-bibtex-icon");
  const copyBibCheck = document.getElementById("copy-bibtex-check");
  const copyBibLabel = document.getElementById("copy-bibtex-label");
  const copyBibStatus = document.getElementById("copy-bibtex-status");
  const pre = document.getElementById("bibtex-block");
  let copyTimer: number | undefined;

  btn?.addEventListener("click", async () => {
    const ok = await copyTextWithFallback(pre?.textContent ?? "");
    if (btn && copyBibLabel) {
      window.clearTimeout(copyTimer);
      copyBibLabel.textContent = ok ? "Copied" : "Copy failed";
      if (copyBibStatus) {
        copyBibStatus.textContent = ok
          ? "Copied BibTeX citation to clipboard"
          : "Could not copy BibTeX citation";
      }
      copyBibIcon?.classList.toggle("hidden", ok);
      copyBibCheck?.classList.toggle("hidden", !ok);
      btn.classList.toggle("border-[#10B981]/50", ok);
      btn.classList.toggle("text-[#34D399]", ok);
      btn.classList.toggle("border-white/[0.1]", !ok);
      btn.classList.toggle("hover:border-white/25", !ok);
      btn.classList.toggle("hover:text-[#F8FAFC]", !ok);
      btn.classList.toggle("text-[#CBD5E1]", !ok);
      copyTimer = window.setTimeout(() => {
        copyBibLabel.textContent = "Copy BibTeX";
        if (copyBibStatus) copyBibStatus.textContent = "";
        copyBibIcon?.classList.remove("hidden");
        copyBibCheck?.classList.add("hidden");
        btn.classList.remove("border-[#10B981]/50", "text-[#34D399]");
        btn.classList.add(
          "border-white/[0.1]",
          "hover:border-white/25",
          "hover:text-[#F8FAFC]",
          "text-[#CBD5E1]",
        );
      }, 2000);
    }
  });

  // Scroll-spy active state for desktop sticky sidebar & <900px collapsible dropdown
  const dialog = document.getElementById(
    "figure-lightbox",
  ) as HTMLDialogElement | null;
  const desktopSidebarMq = window.matchMedia("(min-width: 900px)");
  const tocMobileNav = document.getElementById("toc-mobile-nav");
  const tocDropdownBtn = document.getElementById(
    "toc-dropdown-btn",
  ) as HTMLButtonElement | null;
  const tocDropdownPanel = document.getElementById("toc-dropdown-panel");
  const tocDropdownChevron = document.getElementById("toc-dropdown-chevron");
  const tocActiveLabelEl = document.getElementById("toc-active-label");
  const tocLinks = Array.from(
    document.querySelectorAll<HTMLAnchorElement>("[data-toc-link]"),
  );
  const labelBySectionId = new Map<string, string>();
  for (const link of tocLinks) {
    const id = link.dataset.tocLink;
    const label = link.dataset.tocLabel || link.textContent?.trim();
    if (id && label && !labelBySectionId.has(id)) {
      labelBySectionId.set(id, label);
    }
  }
  const sectionIds = Array.from(
    new Set(tocLinks.map((el) => el.dataset.tocLink).filter(Boolean) as string[]),
  );
  const sectionEls = sectionIds
    .map((id) => document.getElementById(id))
    .filter((el): el is HTMLElement => el !== null);

  let activeSectionId = sectionIds[0] ?? "overview";
  let clickLockUntilMs = 0;

  function setTocDropdownOpen(open: boolean, returnFocus = false) {
    if (!tocDropdownBtn || !tocDropdownPanel) return;
    tocDropdownBtn.setAttribute("aria-expanded", String(open));
    tocDropdownPanel.hidden = !open;
    tocDropdownChevron?.classList.toggle("rotate-180", open);
    if (!open && returnFocus) {
      tocDropdownBtn.focus({ preventScroll: true });
    }
  }

  tocDropdownBtn?.addEventListener("click", () => {
    const isOpen = tocDropdownBtn.getAttribute("aria-expanded") === "true";
    setTocDropdownOpen(!isOpen);
  });

  document.addEventListener("click", (event) => {
    if (
      !tocMobileNav ||
      !tocDropdownPanel ||
      tocDropdownPanel.hidden ||
      !(event.target instanceof Node)
    ) {
      return;
    }
    if (!tocMobileNav.contains(event.target)) {
      setTocDropdownOpen(false);
    }
  });

  document.addEventListener("keydown", (event) => {
    if (
      event.defaultPrevented ||
      event.repeat ||
      event.metaKey ||
      event.ctrlKey ||
      event.altKey ||
      dialog?.open
    ) {
      return;
    }
    if (
      (event.key === "Escape" || event.code === "Escape") &&
      tocDropdownPanel &&
      !tocDropdownPanel.hidden
    ) {
      event.preventDefault();
      setTocDropdownOpen(false, true);
    }
  });

  tocMobileNav?.addEventListener("focusout", (event) => {
    if (
      !tocDropdownPanel ||
      tocDropdownPanel.hidden ||
      !(event.relatedTarget instanceof Node)
    ) {
      return;
    }
    if (!tocMobileNav.contains(event.relatedTarget)) {
      setTocDropdownOpen(false);
    }
  });

  for (const closeEl of document.querySelectorAll("[data-toc-close]")) {
    closeEl.addEventListener("click", () => setTocDropdownOpen(false));
  }

  function applyTocActive(id: string) {
    if (!id) return;
    activeSectionId = id;
    const activeLabel = labelBySectionId.get(id);
    if (tocActiveLabelEl && activeLabel) {
      tocActiveLabelEl.textContent = activeLabel;
    }
    for (const link of tocLinks) {
      const isActive = link.dataset.tocLink === id;
      const variant = link.dataset.tocVariant;
      if (isActive) {
        link.setAttribute("aria-current", "location");
      } else {
        link.removeAttribute("aria-current");
      }

      if (variant === "desktop") {
        link.className = isActive
          ? "block rounded-r-lg -ml-px border-l-2 border-[#38BDF8] pl-3 py-1.5 text-[#F8FAFC] font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
          : "block rounded-r-lg -ml-px border-l-2 border-transparent pl-3 py-1.5 text-[#94A3B8] hover:text-[#E2E8F0] hover:border-white/25 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70";
      } else if (variant === "dropdown") {
        link.className = isActive
          ? "min-h-[44px] flex items-center rounded-r-lg -ml-px border-l-2 border-[#38BDF8] pl-3.5 py-2 text-[#F8FAFC] font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
          : "min-h-[44px] flex items-center rounded-r-lg -ml-px border-l-2 border-transparent pl-3.5 py-2 text-[#94A3B8] hover:text-[#E2E8F0] hover:border-white/25 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70";
      }
    }
  }

  function updateActiveFromScroll() {
    if (!sectionEls.length) return;
    if (performance.now() < clickLockUntilMs) return;

    const scrollBottom = window.scrollY + window.innerHeight;
    const docHeight = document.documentElement.scrollHeight;
    if (docHeight - scrollBottom <= 24) {
      applyTocActive(sectionEls[sectionEls.length - 1].id);
      return;
    }

    const threshold = desktopSidebarMq.matches
      ? Math.min(Math.round(window.innerHeight * 0.35), 280)
      : Math.round(window.innerHeight * 0.42);
    let current = sectionEls[0].id;
    for (const el of sectionEls) {
      if (el.getBoundingClientRect().top <= threshold) {
        current = el.id;
      } else {
        break;
      }
    }
    if (current !== activeSectionId) {
      applyTocActive(current);
    }
  }

  let scrollRaf = 0;
  const scheduleScrollSync = () => {
    if (scrollRaf) return;
    scrollRaf = window.requestAnimationFrame(() => {
      scrollRaf = 0;
      if (desktopSidebarMq.matches) {
        setTocDropdownOpen(false);
      }
      updateActiveFromScroll();
    });
  };

  window.addEventListener("scroll", scheduleScrollSync, { passive: true });
  window.addEventListener("resize", scheduleScrollSync, { passive: true });
  for (const link of tocLinks) {
    link.addEventListener("click", () => {
      const targetId = link.dataset.tocLink;
      if (targetId) {
        clickLockUntilMs = performance.now() + 450;
        applyTocActive(targetId);
        setTocDropdownOpen(false);
      }
    });
  }
  if (window.location.hash) {
    const hashId = window.location.hash.slice(1);
    if (sectionIds.includes(hashId)) {
      applyTocActive(hashId);
    }
  } else {
    updateActiveFromScroll();
  }

  // Accessible zero-flash Figure Lightbox
  const frameEl = document.getElementById("lightbox-frame");
  const loadingEl = document.getElementById("lightbox-loading");
  const errorEl = document.getElementById("lightbox-error");
  const errorLinkEl = document.getElementById(
    "lightbox-error-link",
  ) as HTMLAnchorElement | null;
  const liveEl = document.getElementById("lightbox-live");
  const imgEl = document.getElementById(
    "lightbox-img",
  ) as HTMLImageElement | null;
  const titleEl = document.getElementById("lightbox-title");
  const captionEl = document.getElementById("lightbox-caption");
  const counterEl = document.getElementById("lightbox-counter");
  const openLinkEl = document.getElementById(
    "lightbox-open-link",
  ) as HTMLAnchorElement | null;
  const prevBtn = document.getElementById("lightbox-prev-btn");
  const nextBtn = document.getElementById("lightbox-next-btn");
  const closeBtn = document.getElementById(
    "lightbox-close-btn",
  ) as HTMLButtonElement | null;

  let items: LightboxItem[] = [];
  try {
    items = JSON.parse(dialog?.dataset.items ?? "[]");
  } catch {
    items = [];
  }

  let currentIndex = 0;
  let loadSeq = 0;
  let lastTriggerEl: HTMLElement | null = null;
  const prefetched = new Set<string>();

  function prefetchAdjacent(index: number) {
    for (const delta of [1, -1]) {
      const neighbor =
        items[(((index + delta) % items.length) + items.length) % items.length];
      if (!neighbor || prefetched.has(neighbor.src)) continue;
      prefetched.add(neighbor.src);
      const preload = new Image();
      preload.src = neighbor.src;
    }
  }

  function clearImageState() {
    frameEl?.classList.add("hidden");
    errorEl?.classList.add("hidden");
    if (imgEl) {
      imgEl.classList.add("opacity-0");
      imgEl.removeAttribute("src");
      imgEl.alt = "";
    }
  }

  function renderFigure(index: number) {
    if (!items.length) return;
    currentIndex = ((index % items.length) + items.length) % items.length;
    const item = items[currentIndex];
    const seq = ++loadSeq;

    if (titleEl) titleEl.textContent = item.title;
    if (captionEl) captionEl.textContent = item.caption;
    if (counterEl) {
      counterEl.textContent = `${currentIndex + 1} / ${items.length}`;
    }
    if (openLinkEl) openLinkEl.href = item.src;
    if (errorLinkEl) errorLinkEl.href = item.src;
    if (liveEl) {
      liveEl.textContent = `Showing ${currentIndex + 1} of ${items.length}: ${item.title}`;
    }

    clearImageState();
    loadingEl?.classList.remove("hidden");

    const probe = new Image();
    const showLoaded = () => {
      if (seq !== loadSeq || !imgEl) return;
      const isDark = item.theme === "dark";
      if (frameEl) {
        frameEl.className = isDark
          ? "my-auto rounded-xl bg-[#06080C] p-1 sm:p-1.5 ring-1 ring-white/[0.12] max-w-full"
          : "my-auto rounded-xl bg-[#F3F6FA] p-3 sm:p-4 ring-1 ring-white/10 max-w-full";
      }
      imgEl.className = isDark
        ? "max-h-[64vh] [@media(max-height:480px)]:max-h-[44vh] w-auto max-w-full h-auto block object-contain opacity-0 transition-opacity duration-150"
        : "max-h-[62vh] [@media(max-height:480px)]:max-h-[44vh] w-auto max-w-full h-auto block object-contain opacity-0 transition-opacity duration-150";
      imgEl.src = item.src;
      imgEl.alt = item.alt;
      loadingEl?.classList.add("hidden");
      errorEl?.classList.add("hidden");
      requestAnimationFrame(() => {
        if (seq === loadSeq) {
          imgEl.classList.remove("opacity-0");
        }
      });
      prefetchAdjacent(currentIndex);
    };

    let handled = false;
    const handleLoad = () => {
      if (handled) return;
      handled = true;
      if (typeof probe.decode === "function") {
        void probe
          .decode()
          .catch(() => {})
          .finally(showLoaded);
      } else {
        showLoaded();
      }
    };

    probe.onload = handleLoad;
    probe.onerror = () => {
      if (handled || seq !== loadSeq) return;
      handled = true;
      loadingEl?.classList.add("hidden");
      errorEl?.classList.remove("hidden");
      if (liveEl) {
        liveEl.textContent = "";
      }
    };
    probe.src = item.src;
    if (probe.complete && probe.naturalWidth > 0) {
      handleLoad();
    }
  }

  function openLightbox(index: number, trigger: HTMLElement | null) {
    if (!dialog || !items.length) return;
    lastTriggerEl =
      trigger && tocDropdownPanel?.contains(trigger) ? tocDropdownBtn : trigger;
    setTocDropdownOpen(false);
    renderFigure(index);
    if (!dialog.open) {
      dialog.showModal();
    }
    closeBtn?.focus({ preventScroll: true });
  }

  document.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    const trigger = target.closest<HTMLElement>("[data-lightbox-index]");
    if (!trigger) return;
    const idx = Number.parseInt(trigger.dataset.lightboxIndex ?? "0", 10);
    openLightbox(Number.isNaN(idx) ? 0 : idx, trigger);
  });

  prevBtn?.addEventListener("click", () => renderFigure(currentIndex - 1));
  nextBtn?.addEventListener("click", () => renderFigure(currentIndex + 1));
  closeBtn?.addEventListener("click", () => dialog?.close());

  dialog?.addEventListener("click", (event) => {
    if (event.target === dialog) {
      dialog.close();
    }
  });

  dialog?.addEventListener("keydown", (event) => {
    if (
      !dialog.open ||
      event.defaultPrevented ||
      event.metaKey ||
      event.ctrlKey ||
      event.altKey ||
      event.shiftKey
    ) {
      return;
    }
    if (event.key === "ArrowLeft") {
      event.preventDefault();
      renderFigure(currentIndex - 1);
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      renderFigure(currentIndex + 1);
    }
  });

  dialog?.addEventListener("close", () => {
    loadSeq += 1;
    clearImageState();
    loadingEl?.classList.add("hidden");
    if (
      lastTriggerEl &&
      lastTriggerEl.isConnected &&
      lastTriggerEl.closest("[inert]") === null &&
      !lastTriggerEl.matches(":disabled") &&
      lastTriggerEl.getAttribute("aria-disabled") !== "true" &&
      lastTriggerEl.getClientRects().length > 0
    ) {
      lastTriggerEl.focus({ preventScroll: true });
    }
    lastTriggerEl = null;
  });
}
