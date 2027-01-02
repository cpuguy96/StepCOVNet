import { useEffect, useId, useMemo, useRef, useState } from "react";

export interface OnlineVerifyModalProps {
  open: boolean;
  cloudApiUrl: string;
  requestId: string;
  onToken: (token: string) => void;
  onError: (message: string) => void;
  onCancel: () => void;
}

const VERIFY_TIMEOUT_MS = 45_000;
const SHOW_WAITING_MS = 3_500;
const IFRAME_TITLE = "StepCOVNet security check";

/**
 * Embedded Cloudflare Turnstile verification frame for Desktop Online mode.
 *
 * Stays visually hidden while Cloudflare performs silent verification and
 * reveals a focused obsidian dialog only if an interactive challenge is
 * requested or verification takes longer than a few seconds.
 */
export function OnlineVerifyModal({
  open,
  cloudApiUrl,
  requestId,
  onToken,
  onError,
  onCancel,
}: OnlineVerifyModalProps) {
  const titleId = useId();
  const [interactive, setInteractive] = useState(false);
  const [slowWaiting, setSlowWaiting] = useState(false);
  const settledRef = useRef(false);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const iframeRef = useRef<HTMLIFrameElement | null>(null);
  const onTokenRef = useRef(onToken);
  const onErrorRef = useRef(onError);
  const onCancelRef = useRef(onCancel);

  onTokenRef.current = onToken;
  onErrorRef.current = onError;
  onCancelRef.current = onCancel;

  const normalizedCloudUrl = useMemo(
    () => (cloudApiUrl || "https://stepcov.net").replace(/\/+$/, ""),
    [cloudApiUrl],
  );
  const expectedOrigin = useMemo(() => {
    try {
      return new URL(normalizedCloudUrl).origin;
    } catch {
      return "https://stepcov.net";
    }
  }, [normalizedCloudUrl]);

  const iframeSrc = useMemo(() => {
    if (!open || typeof window === "undefined") return "";
    const params = new URLSearchParams({
      origin: window.location.origin,
      req: requestId,
    });
    return `${normalizedCloudUrl}/desktop-verify?${params.toString()}`;
  }, [open, normalizedCloudUrl, requestId]);

  useEffect(() => {
    if (!open) {
      setInteractive(false);
      setSlowWaiting(false);
      settledRef.current = false;
      return;
    }
    settledRef.current = false;
    setInteractive(false);
    setSlowWaiting(false);

    const onMessage = (ev: MessageEvent) => {
      if (settledRef.current) return;
      if (ev.origin !== expectedOrigin) return;
      const frameWin = iframeRef.current?.contentWindow;
      if (frameWin && ev.source !== frameWin) return;
      const data = ev.data as {
        type?: string;
        requestId?: string;
        token?: string;
        message?: string;
      } | null;
      if (!data || typeof data !== "object") return;
      if (data.requestId !== requestId) return;

      if (data.type === "stepcovnet:turnstile:interactive") {
        setInteractive(true);
      } else if (
        data.type === "stepcovnet:turnstile:token" &&
        typeof data.token === "string" &&
        data.token.trim().length > 0
      ) {
        settledRef.current = true;
        onTokenRef.current(data.token.trim());
      } else if (data.type === "stepcovnet:turnstile:error") {
        settledRef.current = true;
        onErrorRef.current(
          data.message ||
            "Security check failed. Check your connection and try again.",
        );
      }
    };

    const slowTimer = window.setTimeout(() => {
      if (!settledRef.current) setSlowWaiting(true);
    }, SHOW_WAITING_MS);

    const timeoutTimer = window.setTimeout(() => {
      if (!settledRef.current) {
        settledRef.current = true;
        onErrorRef.current(
          "Security check timed out. Check your internet connection or switch to Offline mode.",
        );
      }
    }, VERIFY_TIMEOUT_MS);

    window.addEventListener("message", onMessage);
    return () => {
      window.clearTimeout(slowTimer);
      window.clearTimeout(timeoutTimer);
      window.removeEventListener("message", onMessage);
    };
  }, [open, expectedOrigin, requestId]);

  const visible = open && (interactive || slowWaiting);

  useEffect(() => {
    if (!open || typeof window === "undefined") return;
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key !== "Escape" && ev.code !== "Escape") return;
      if (ev.defaultPrevented || ev.repeat || ev.metaKey || ev.ctrlKey || ev.altKey) return;
      if (visible) {
        ev.preventDefault();
        ev.stopPropagation();
        settledRef.current = true;
        onCancelRef.current();
      } else {
        settledRef.current = true;
        onCancelRef.current();
      }
    };
    window.addEventListener("keydown", onKeyDown, visible);
    return () => window.removeEventListener("keydown", onKeyDown, visible);
  }, [open, visible]);

  useEffect(() => {
    if (!visible || typeof document === "undefined") return;
    const prev = document.activeElement as HTMLElement | null;
    const dialogEl = dialogRef.current;
    dialogEl?.focus({ preventScroll: true });
    return () => {
      if (!prev || !prev.isConnected) return;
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
        Boolean(dialogEl?.contains(cur));
      if (focusInsideOrLost) {
        prev.focus({ preventScroll: true });
      }
    };
  }, [visible]);

  if (!open) return null;

  return (
    <div
      ref={dialogRef}
      tabIndex={visible ? -1 : undefined}
      role={visible ? "dialog" : undefined}
      aria-modal={visible ? true : undefined}
      aria-labelledby={visible ? titleId : undefined}
      aria-hidden={!visible || undefined}
      inert={!visible || undefined}
      className={
        visible
          ? "fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-4 focus:outline-none"
          : "fixed left-0 top-0 w-[340px] h-[180px] opacity-0 pointer-events-none overflow-hidden -z-10"
      }
    >
      <div className="w-full max-w-sm rounded-2xl border border-white/[0.12] bg-[#0C1019] shadow-2xl overflow-hidden">
        <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between gap-2">
          <h2 id={titleId} className="text-xs font-semibold text-[#F8FAFC]">
            Security check
          </h2>
          <button
            type="button"
            tabIndex={visible ? undefined : -1}
            onClick={() => {
              settledRef.current = true;
              onCancel();
            }}
            className="h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.25] text-xs font-medium text-[#CBD5E1] hover:text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            Cancel
          </button>
        </div>
        <div className="p-2 bg-[#06080C]">
          <iframe
            ref={iframeRef}
            tabIndex={visible ? undefined : -1}
            title={IFRAME_TITLE}
            aria-label={IFRAME_TITLE}
            src={iframeSrc || undefined}
            sandbox="allow-scripts allow-same-origin allow-forms allow-popups allow-popups-to-escape-sandbox"
            className="w-full h-[180px] border-0 rounded-xl bg-[#06080C]"
          />
        </div>
      </div>
    </div>
  );
}
