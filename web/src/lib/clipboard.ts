export async function copyTextWithFallback(text: string): Promise<boolean> {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand fallback (e.g. non-HTTPS / restricted context)
    }
  }
  if (typeof document === "undefined" || !document.body) return false;
  const prevActive =
    document.activeElement instanceof HTMLElement &&
    document.activeElement !== document.body &&
    document.activeElement !== document.documentElement
      ? document.activeElement
      : null;
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "");
  textarea.setAttribute("aria-hidden", "true");
  textarea.tabIndex = -1;
  textarea.style.position = "fixed";
  textarea.style.top = "0";
  textarea.style.left = "0";
  textarea.style.opacity = "0";
  textarea.style.pointerEvents = "none";
  document.body.appendChild(textarea);
  try {
    textarea.focus({ preventScroll: true });
    textarea.select();
    return document.execCommand("copy");
  } catch {
    return false;
  } finally {
    const activeBeforeRemove = document.activeElement;
    if (textarea.parentNode) {
      textarea.parentNode.removeChild(textarea);
    }
    const cur = document.activeElement;
    const focusSafeToRestore =
      activeBeforeRemove === textarea ||
      !cur ||
      cur === document.body ||
      cur === document.documentElement;
    if (
      focusSafeToRestore &&
      prevActive &&
      prevActive.isConnected &&
      prevActive.closest("[inert]") === null &&
      !prevActive.hasAttribute("disabled") &&
      !prevActive.matches?.(":disabled") &&
      prevActive.getAttribute("aria-disabled") !== "true" &&
      prevActive.getClientRects().length > 0
    ) {
      prevActive.focus({ preventScroll: true });
    }
  }
}
