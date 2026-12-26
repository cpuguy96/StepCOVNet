import { describe, expect, it } from "vitest";
import { detectDownloadPlatform } from "../src/lib/platform";

describe("detectDownloadPlatform", () => {
  it("detects desktop Windows, macOS, and Linux accurately", () => {
    const win = detectDownloadPlatform(
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0",
    );
    expect(win.isMobile).toBe(false);
    expect(win.detectedDesktop).toBe("windows");
    expect(win.order).toEqual(["windows", "macos", "linux"]);

    const mac = detectDownloadPlatform(
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/605.1.15",
      0,
    );
    expect(mac.isMobile).toBe(false);
    expect(mac.detectedDesktop).toBe("macos");
    expect(mac.order).toEqual(["macos", "windows", "linux"]);

    const linux = detectDownloadPlatform(
      "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0",
      0,
    );
    expect(linux.isMobile).toBe(false);
    expect(linux.detectedDesktop).toBe("linux");
    expect(linux.order).toEqual(["linux", "windows", "macos"]);
    const macSingleTouch = detectDownloadPlatform(
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/605.1.15",
      1,
    );
    expect(macSingleTouch.isMobile).toBe(false);
    expect(macSingleTouch.detectedDesktop).toBe("macos");

    const winHintPrecedence = detectDownloadPlatform(
      "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0",
      0,
      "Windows",
      false,
    );
    expect(winHintPrecedence.isMobile).toBe(false);
    expect(winHintPrecedence.detectedDesktop).toBe("windows");

    const winTouchLaptop = detectDownloadPlatform(
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0",
      10,
      "Windows",
      false,
    );
    expect(winTouchLaptop.isMobile).toBe(false);
    expect(winTouchLaptop.detectedDesktop).toBe("windows");

    const linuxTouchLaptop = detectDownloadPlatform(
      "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0",
      10,
      "Linux",
      false,
    );
    expect(linuxTouchLaptop.isMobile).toBe(false);
    expect(linuxTouchLaptop.detectedDesktop).toBe("linux");

    const macHintPrecedence = detectDownloadPlatform(
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
      0,
      "  macOS ",
      false,
    );
    expect(macHintPrecedence.isMobile).toBe(false);
    expect(macHintPrecedence.detectedDesktop).toBe("macos");

    const emptyUa = detectDownloadPlatform("");
    expect(emptyUa.isMobile).toBe(false);
    expect(emptyUa.detectedDesktop).toBe("windows");
  });

  it("classifies iPhone, Android, tablets, and desktop-UA iPadOS as mobile (never falsely promoting Windows)", () => {
    const iphone = detectDownloadPlatform(
      "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148",
      5,
    );
    expect(iphone.isMobile).toBe(true);
    expect(iphone.detectedDesktop).toBeNull();

    const android = detectDownloadPlatform(
      "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 Chrome/131.0 Mobile Safari/537.36",
      5,
    );
    expect(android.isMobile).toBe(true);
    expect(android.detectedDesktop).toBeNull();

    const androidTablet = detectDownloadPlatform(
      "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0",
      5,
      "Android",
      false,
    );
    expect(androidTablet.isMobile).toBe(true);
    expect(androidTablet.detectedDesktop).toBeNull();

    const iosHint = detectDownloadPlatform(
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
      0,
      "iOS",
      false,
    );
    expect(iosHint.isMobile).toBe(true);
    expect(iosHint.detectedDesktop).toBeNull();

    const ipadosHint = detectDownloadPlatform(
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
      0,
      "iPadOS",
      false,
    );
    expect(ipadosHint.isMobile).toBe(true);
    expect(ipadosHint.detectedDesktop).toBeNull();

    const ipadDesktopUa = detectDownloadPlatform(
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Version/18.0 Safari/605.1.15",
      5,
    );
    expect(ipadDesktopUa.isMobile).toBe(true);
    expect(ipadDesktopUa.detectedDesktop).toBeNull();

    const winMobileHint = detectDownloadPlatform(
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
      5,
      "Windows",
      true,
    );
    expect(winMobileHint.isMobile).toBe(true);
    expect(winMobileHint.detectedDesktop).toBeNull();

    const crosMobile = detectDownloadPlatform(
      "Mozilla/5.0 (X11; CrOS aarch64 15000.0) AppleWebKit/537.36 Mobile Safari/537.36",
      5,
    );
    expect(crosMobile.isMobile).toBe(true);
    expect(crosMobile.detectedDesktop).toBeNull();

    const uaHintsMobile = detectDownloadPlatform(
      "Mozilla/5.0 (Linux; x86_64) Chrome/131.0",
      0,
      "Android",
      true,
    );
    expect(uaHintsMobile.isMobile).toBe(true);
    expect(uaHintsMobile.detectedDesktop).toBeNull();
  });
});
