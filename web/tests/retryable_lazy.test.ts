import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { copyTextWithFallback } from "../src/lib/clipboard";
import {
  LazyChunkBoundary,
  createRetryableLazy,
} from "../src/lib/retryableLazy";

function wireBoundaryState(boundary: LazyChunkBoundary): void {
  boundary.setState = ((updater: unknown) => {
    const next =
      typeof updater === "function"
        ? (updater as (s: typeof boundary.state) => Partial<typeof boundary.state>)(
            boundary.state,
          )
        : (updater as Partial<typeof boundary.state>);
    boundary.state = { ...boundary.state, ...next };
  }) as typeof boundary.setState;
}

describe("createRetryableLazy & LazyChunkBoundary", () => {
  it("re-invokes loader through stable Component wrapper after reset()", async () => {
    let calls = 0;
    const handle = createRetryableLazy(() => {
      calls += 1;
      if (calls === 1) {
        return Promise.reject(new Error("simulated chunk failure"));
      }
      return Promise.resolve({
        default: () => createElement("span", null, "recovered"),
      });
    });

    const StableWrapper = handle.Component;
    type LazyWrapperFn = (p: Record<string, never>) => {
      type: { _init: (p: unknown) => unknown; _payload: unknown };
    };
    const invokeWrapper = StableWrapper as unknown as LazyWrapperFn;

    const firstEl = invokeWrapper({});
    try {
      firstEl.type._init(firstEl.type._payload);
    } catch (thrown) {
      if (thrown instanceof Promise) {
        await thrown.catch(() => {});
      }
    }
    expect(calls).toBe(1);

    handle.reset();
    const secondEl = invokeWrapper({});
    expect(secondEl.type).not.toBe(firstEl.type);
    try {
      secondEl.type._init(secondEl.type._payload);
    } catch (thrown) {
      if (thrown instanceof Promise) {
        await thrown;
      }
    }
    expect(calls).toBe(2);
    expect(renderToStaticMarkup(createElement(StableWrapper))).toBe(
      "<span>recovered</span>",
    );
  });

  it("renders preloaded modules synchronously without Suspense suspension and resets cleanly", async () => {
    let calls = 0;
    const handle = createRetryableLazy(() => {
      calls += 1;
      const version = calls;
      return Promise.resolve({
        default: () => createElement("span", null, `v${version}`),
      });
    });

    // Deduplicate concurrent preloads and populate the synchronous component cache
    await Promise.all([handle.load(), handle.load()]);
    expect(calls).toBe(1);
    // Renders immediately via renderToStaticMarkup (no Suspense boundary needed)
    expect(renderToStaticMarkup(createElement(handle.Component))).toBe(
      "<span>v1</span>",
    );

    // reset() clears the synchronous cache so a subsequent preload fetches fresh
    handle.reset();
    await handle.load();
    expect(calls).toBe(2);
    expect(renderToStaticMarkup(createElement(handle.Component))).toBe(
      "<span>v2</span>",
    );
  });

  it("ignores stale in-flight load() resolve/reject after reset() and preserves Lazy elementType once mounted cold", async () => {
    // 1. Stale resolve after reset() must never overwrite fresh module
    let resolveP1!: (m: { default: () => ReturnType<typeof createElement> }) => void;
    let resolveP2!: (m: { default: () => ReturnType<typeof createElement> }) => void;
    let calls = 0;
    const staleResolveHandle = createRetryableLazy(() => {
      calls += 1;
      return new Promise<{ default: () => ReturnType<typeof createElement> }>(
        (resolve) => {
          if (calls === 1) resolveP1 = resolve;
          else resolveP2 = resolve;
        },
      );
    });
    const p1 = staleResolveHandle.load();
    staleResolveHandle.reset();
    const p2 = staleResolveHandle.load();
    resolveP1({ default: () => createElement("span", null, "stale") });
    await p1;
    // Stale p1 must NOT populate resolved cache for epoch 2: cold mount still uses React.lazy
    type LazyWrapperFn = (p: Record<string, never>) => {
      type: {
        $$typeof?: symbol;
        _init: (p: unknown) => unknown;
        _payload: unknown;
      };
    };
    const coldEl = (staleResolveHandle.Component as unknown as LazyWrapperFn)({});
    expect(coldEl.type.$$typeof).toBe(Symbol.for("react.lazy"));
    // Simulate React mounting the cold lazy element while p2 is still in-flight
    let thrownPromise: Promise<unknown> | null = null;
    try {
      coldEl.type._init(coldEl.type._payload);
    } catch (thrown) {
      if (thrown instanceof Promise) thrownPromise = thrown;
    }
    expect(thrownPromise).not.toBeNull();
    resolveP2({ default: () => createElement("span", null, "fresh") });
    await Promise.all([p2, thrownPromise]);
    // Because coldEl already mounted the lazy handle in epoch 2, subsequent renders
    // stay on the same lazy elementType (never flipping Lazy -> FunctionComponent)
    const afterResolveEl = (
      staleResolveHandle.Component as unknown as LazyWrapperFn
    )({});
    expect(afterResolveEl.type).toBe(coldEl.type);
    expect(renderToStaticMarkup(createElement(staleResolveHandle.Component))).toBe(
      "<span>fresh</span>",
    );

    // Calling reset() after a cold lazy mount clears renderedLazy so a subsequent
    // preload returns to synchronous resolved-component rendering.
    let coldResetCalls = 0;
    const coldResetHandle = createRetryableLazy(() => {
      coldResetCalls += 1;
      const v = coldResetCalls;
      return Promise.resolve({
        default: () => createElement("span", null, `cr-${v}`),
      });
    });
    const coldMountFirst = (coldResetHandle.Component as unknown as LazyWrapperFn)({});
    expect(coldMountFirst.type.$$typeof).toBe(Symbol.for("react.lazy"));
    coldResetHandle.reset();
    await coldResetHandle.load();
    const afterResetPreload = (coldResetHandle.Component as unknown as LazyWrapperFn)({});
    expect(afterResetPreload.type.$$typeof).toBeUndefined();
    expect(renderToStaticMarkup(createElement(coldResetHandle.Component))).toBe(
      "<span>cr-1</span>",
    );

    // 2. Stale reject after reset() must NOT wipe in-flight p2 pending promise
    let rejectR1!: (err: Error) => void;
    let resolveR2!: (m: { default: () => ReturnType<typeof createElement> }) => void;
    let rCalls = 0;
    const staleRejectHandle = createRetryableLazy(() => {
      rCalls += 1;
      return new Promise<{ default: () => ReturnType<typeof createElement> }>(
        (resolve, reject) => {
          if (rCalls === 1) rejectR1 = reject;
          else resolveR2 = resolve;
        },
      );
    });
    const r1 = staleRejectHandle.load();
    staleRejectHandle.reset();
    const r2 = staleRejectHandle.load();
    rejectR1(new Error("stale failure"));
    await expect(r1).rejects.toThrow("stale failure");
    // Concurrent .load() must still share r2 instead of firing a 3rd request
    const r2Dup = staleRejectHandle.load();
    expect(r2Dup).toBe(r2);
    expect(rCalls).toBe(2);
    resolveR2({ default: () => createElement("span", null, "ok-after-stale-reject") });
    await r2;
    expect(renderToStaticMarkup(createElement(staleRejectHandle.Component))).toBe(
      "<span>ok-after-stale-reject</span>",
    );

    // 3. Direct .load() rejection clears pending so a retry succeeds cleanly
    let failOnce = 0;
    const retryLoadHandle = createRetryableLazy(() => {
      failOnce += 1;
      if (failOnce === 1) return Promise.reject(new Error("network blip"));
      return Promise.resolve({
        default: () => createElement("span", null, "loaded-second-try"),
      });
    });
    await expect(retryLoadHandle.load()).rejects.toThrow("network blip");
    await retryLoadHandle.load();
    expect(failOnce).toBe(2);
    expect(renderToStaticMarkup(createElement(retryLoadHandle.Component))).toBe(
      "<span>loaded-second-try</span>",
    );
  });

  it("defers retry while hidden (active=false), retries on reopen/resetKey/dismiss, resets on unmount, and renders fixed/overlay dialogs", () => {
    const onRetry = vi.fn();
    const onDismiss = vi.fn();
    const props = {
      children: createElement("div", null, "ok"),
      resetKey: "a",
      active: true,
      label: "chart editor",
      variant: "fixed" as const,
      onRetry,
      onDismiss,
    };
    const boundary = new LazyChunkBoundary(props);
    wireBoundaryState(boundary);

    boundary.state = { hasError: true, retryNonce: 0 };
    const errorHtml = renderToStaticMarkup(boundary.render());
    const alertDialogTag = errorHtml.match(/<div\b[^>]*role="alertdialog"[^>]*>/)?.[0] ?? "";
    const alertTitleId = alertDialogTag.match(/aria-labelledby="([^"]+)"/)?.[1];
    expect(alertDialogTag).toContain('aria-modal="true"');
    expect(alertTitleId, "Modal LazyChunkBoundary missing aria-labelledby").toBeTruthy();
    expect(errorHtml).toMatch(
      new RegExp(`<p\\b[^>]*id="${alertTitleId!.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"[^>]*>Could not load chart editor\\.</p>`),
    );
    expect(errorHtml).toContain("fixed inset-0");

    // Inline variant places role="alert" strictly on the <p> message (never wrapping interactive buttons)
    const inlineBoundary = new LazyChunkBoundary({
      ...props,
      variant: "inline",
    });
    wireBoundaryState(inlineBoundary);
    inlineBoundary.state = { hasError: true, retryNonce: 0 };
    const inlineHtml = renderToStaticMarkup(inlineBoundary.render());
    expect(inlineHtml).not.toContain('role="alertdialog"');
    expect(inlineHtml).not.toContain("aria-modal=");
    expect(inlineHtml).toMatch(/<p\b[^>]*role="alert"[^>]*>Could not load chart editor\.<\/p>/);
    const alertBlock = inlineHtml.match(/<p\b[^>]*role="alert"[^>]*>[\s\S]*?<\/p>/)?.[0] ?? "";
    expect(alertBlock).not.toContain("<button");

    const setBoundaryProps = (next: Partial<typeof props>) => {
      Object.assign(boundary, { props: { ...props, ...next } });
    };

    // Hiding a kept-mounted view (active: true -> false) renders null without retrying in background
    setBoundaryProps({ active: false });
    boundary.componentDidUpdate({ ...props, active: true });
    expect(onRetry).toHaveBeenCalledTimes(0);
    expect(boundary.state.hasError).toBe(true);
    expect(boundary.render()).toBeNull();

    // Reopening (active: false -> true) resets lazy handle & retries cleanly
    setBoundaryProps({ active: true });
    boundary.componentDidUpdate({ ...props, active: false });
    expect(onRetry).toHaveBeenCalledTimes(1);
    expect(boundary.state.hasError).toBe(false);
    expect(boundary.state.retryNonce).toBe(1);

    // Changing resetKey while active resets & retries
    boundary.state = { hasError: true, retryNonce: 1 };
    setBoundaryProps({ resetKey: "b", variant: "overlay" as unknown as "fixed" });
    const overlayHtml = renderToStaticMarkup(boundary.render());
    expect(overlayHtml).toContain("absolute inset-0");
    boundary.componentDidUpdate({ ...props, resetKey: "a" });
    expect(onRetry).toHaveBeenCalledTimes(2);
    expect(boundary.state.hasError).toBe(false);

    // Unmounting while in error state resets rejected lazy handle for next mount
    boundary.state = { hasError: true, retryNonce: 2 };
    boundary.componentWillUnmount();
    expect(onRetry).toHaveBeenCalledTimes(3);

    // Dismissing calls both onRetry and onDismiss
    boundary.handleDismiss();
    expect(onRetry).toHaveBeenCalledTimes(4);
    expect(onDismiss).toHaveBeenCalledTimes(1);
  });

  it("guards modal focus restoration, Tab focus trap, and Escape against modifiers/repeat/defaultPrevented", () => {
    const src = readFileSync(
      resolve(__dirname, "../src/lib/retryableLazy.tsx"),
      "utf-8",
    );
    expect(src).toContain("active instanceof HTMLElement");
    expect(src).toContain("active !== document.body");
    expect(src).toContain("active !== document.documentElement");
    expect(src).toContain("const cardEl = cardRef.current;");
    expect(src).toContain("Boolean(cardEl?.contains(cur))");
    expect(src).toContain('prev.closest("[inert]") === null');
    expect(src).toContain('!prev.hasAttribute("disabled")');
    expect(src).toContain('!prev.matches?.(":disabled")');
    expect(src).toContain('prev.getAttribute("aria-disabled") !== "true"');
    expect(src).toContain("prev.getClientRects().length > 0");
    expect(src).toContain("prev.focus({ preventScroll: true });");
    expect(src).toContain("const onTabKeyDown = (e: KeyboardEvent) => {");
    expect(src).toContain('e.key !== "Tab"');
    expect(src).toContain('window.addEventListener("keydown", onTabKeyDown, true)');
    expect(src).toContain(
      'window.removeEventListener("keydown", onTabKeyDown, true)',
    );
    expect(src).toContain('e.key === "Escape" || e.code === "Escape"');
    expect(src).toContain(
      "e.defaultPrevented || e.repeat || e.metaKey || e.ctrlKey || e.altKey",
    );
  });
});

describe("copyTextWithFallback", () => {
  class StubHtmlElement {
    isConnected = true;
    attrs = new Map<string, string>();
    inert = false;
    disabledMatch = false;
    visible = true;
    tabIndex = 0;
    value = "";
    style: Record<string, string> = {};
    parentNode: { removeChild: (el: StubHtmlElement) => void } | null = null;
    focusCalls: Array<{ preventScroll?: boolean } | undefined> = [];
    selectCalls = 0;

    setAttribute(name: string, value: string): void {
      this.attrs.set(name, value);
    }

    getAttribute(name: string): string | null {
      return this.attrs.get(name) ?? null;
    }

    hasAttribute(name: string): boolean {
      return this.attrs.has(name);
    }

    closest(selector: string): StubHtmlElement | null {
      return selector === "[inert]" && this.inert ? this : null;
    }

    matches(selector: string): boolean {
      return selector === ":disabled" && (this.disabledMatch || this.hasAttribute("disabled"));
    }

    getClientRects(): Array<{ width: number; height: number }> {
      return this.visible ? [{ width: 80, height: 32 }] : [];
    }

    focus(opts?: { preventScroll?: boolean }): void {
      this.focusCalls.push(opts);
    }

    select(): void {
      this.selectCalls += 1;
    }
  }

  function installDomHarness(opts: {
    activeEl?: StubHtmlElement | null;
    clipboardWrite?: (text: string) => Promise<void>;
    execCommandImpl?: (cmd: string) => boolean;
  }) {
    const body = new StubHtmlElement();
    const documentElement = new StubHtmlElement();
    const children: StubHtmlElement[] = [];
    let createdTextarea: StubHtmlElement | null = null;
    const fakeDoc: {
      body: StubHtmlElement;
      documentElement: StubHtmlElement;
      activeElement: StubHtmlElement | null;
      createElement: (tag: string) => StubHtmlElement;
      execCommand: (cmd: string) => boolean;
    } = {
      body,
      documentElement,
      activeElement: opts.activeEl ?? null,
      createElement: (tag: string) => {
        expect(tag).toBe("textarea");
        const ta = new StubHtmlElement();
        const origFocus = ta.focus.bind(ta);
        ta.focus = (focusOpts?: { preventScroll?: boolean }) => {
          origFocus(focusOpts);
          fakeDoc.activeElement = ta;
        };
        const origSelect = ta.select.bind(ta);
        ta.select = () => {
          origSelect();
          fakeDoc.activeElement = ta;
        };
        createdTextarea = ta;
        return ta;
      },
      execCommand: (cmd: string) => {
        expect(cmd).toBe("copy");
        return opts.execCommandImpl ? opts.execCommandImpl(cmd) : true;
      },
    };
    const bodyWithDom = body as StubHtmlElement & {
      appendChild: (el: StubHtmlElement) => void;
      removeChild: (el: StubHtmlElement) => void;
    };
    bodyWithDom.appendChild = (el: StubHtmlElement) => {
      children.push(el);
      el.parentNode = bodyWithDom;
    };
    bodyWithDom.removeChild = (el: StubHtmlElement) => {
      const idx = children.indexOf(el);
      if (idx >= 0) children.splice(idx, 1);
      el.parentNode = null;
      if (fakeDoc.activeElement === el) {
        fakeDoc.activeElement = body;
      }
    };

    vi.stubGlobal("HTMLElement", StubHtmlElement);
    vi.stubGlobal("document", fakeDoc);
    vi.stubGlobal(
      "navigator",
      opts.clipboardWrite ? { clipboard: { writeText: opts.clipboardWrite } } : {},
    );
    return {
      children,
      fakeDoc,
      getCreatedTextarea: () => createdTextarea,
    };
  }

  it("uses navigator.clipboard.writeText directly when available", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    const { children } = installDomHarness({ clipboardWrite: writeText });
    try {
      const ok = await copyTextWithFallback("hello chart");
      expect(ok).toBe(true);
      expect(writeText).toHaveBeenCalledWith("hello chart");
      expect(children).toHaveLength(0);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("falls back to readonly aria-hidden textarea, removes it, and restores focus with preventScroll", async () => {
    const prevBtn = new StubHtmlElement();
    const { children, getCreatedTextarea } = installDomHarness({
      activeEl: prevBtn,
      clipboardWrite: vi.fn().mockRejectedValue(new Error("NotAllowedError")),
      execCommandImpl: () => true,
    });
    try {
      const ok = await copyTextWithFallback("fallback text");
      expect(ok).toBe(true);
      const ta = getCreatedTextarea();
      expect(ta).not.toBeNull();
      expect(ta!.value).toBe("fallback text");
      expect(ta!.hasAttribute("readonly")).toBe(true);
      expect(ta!.getAttribute("aria-hidden")).toBe("true");
      expect(ta!.tabIndex).toBe(-1);
      expect(ta!.style.pointerEvents).toBe("none");
      expect(ta!.focusCalls).toEqual([{ preventScroll: true }]);
      expect(ta!.selectCalls).toBe(1);
      expect(children).toHaveLength(0);
      expect(prevBtn.focusCalls).toEqual([{ preventScroll: true }]);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("cleans up the fallback textarea even when execCommand throws and restores focus safely", async () => {
    const prevBtn = new StubHtmlElement();
    const { children } = installDomHarness({
      activeEl: prevBtn,
      execCommandImpl: () => {
        throw new Error("execCommand blocked");
      },
    });
    try {
      const ok = await copyTextWithFallback("boom");
      expect(ok).toBe(false);
      expect(children).toHaveLength(0);
      expect(prevBtn.focusCalls).toEqual([{ preventScroll: true }]);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("skips restoring focus when previous element is disconnected, inert, disabled, or hidden", async () => {
    const variants: Array<(el: StubHtmlElement) => void> = [
      (el) => {
        el.isConnected = false;
      },
      (el) => {
        el.inert = true;
      },
      (el) => {
        el.setAttribute("disabled", "");
      },
      (el) => {
        el.disabledMatch = true;
      },
      (el) => {
        el.setAttribute("aria-disabled", "true");
      },
      (el) => {
        el.visible = false;
      },
    ];
    for (const mutate of variants) {
      const prevBtn = new StubHtmlElement();
      mutate(prevBtn);
      const { children } = installDomHarness({ activeEl: prevBtn });
      try {
        const ok = await copyTextWithFallback("guarded");
        expect(ok).toBe(true);
        expect(children).toHaveLength(0);
        expect(prevBtn.focusCalls).toHaveLength(0);
      } finally {
        vi.unstubAllGlobals();
      }
    }
  });
});
