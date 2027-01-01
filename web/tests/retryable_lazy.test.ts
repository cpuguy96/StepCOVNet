import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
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
    expect(errorHtml).toContain('role="alertdialog"');
    expect(errorHtml).toContain('aria-modal="true"');
    expect(errorHtml).toContain("fixed inset-0");
    expect(errorHtml).toContain("Could not load chart editor.");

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
});
