export type DesktopPlatform = "windows" | "macos" | "linux";

export interface PlatformDetection {
  readonly isMobile: boolean;
  readonly detectedDesktop: DesktopPlatform | null;
  readonly order: readonly [DesktopPlatform, DesktopPlatform, DesktopPlatform];
}

/**
 * Classifies the visitor's OS for the /download page.
 * Mobile and tablet visitors (iOS, iPadOS incl. desktop-class Safari UA, Android)
 * return `isMobile: true` with `detectedDesktop: null` so they never see a false
 * "Download for Windows" primary CTA for a desktop-only installer.
 */
export function detectDownloadPlatform(
  userAgent: string,
  maxTouchPoints = 0,
  uaDataPlatform?: string | null,
  uaDataMobile?: boolean | null,
): PlatformDetection {
  const ua = userAgent || "";
  const hintPlatform = (uaDataPlatform || "").trim().toLowerCase();

  const isIpadDesktopUa = /Macintosh/i.test(ua) && maxTouchPoints > 1;
  const isMobileUa =
    /Android|iPhone|iPad|iPod|Mobile|Windows Phone|CrOS.*Mobile/i.test(ua);
  const isMobile =
    Boolean(uaDataMobile) ||
    hintPlatform === "android" ||
    hintPlatform === "ios" ||
    hintPlatform === "ipados" ||
    isMobileUa ||
    isIpadDesktopUa;

  if (isMobile) {
    return {
      isMobile: true,
      detectedDesktop: null,
      order: ["windows", "macos", "linux"],
    };
  }

  if (hintPlatform === "windows") {
    return {
      isMobile: false,
      detectedDesktop: "windows",
      order: ["windows", "macos", "linux"],
    };
  }

  if (hintPlatform === "macos" || /Macintosh|Mac OS X/i.test(ua)) {
    return {
      isMobile: false,
      detectedDesktop: "macos",
      order: ["macos", "windows", "linux"],
    };
  }

  if (hintPlatform === "linux" || /Linux|X11/i.test(ua)) {
    return {
      isMobile: false,
      detectedDesktop: "linux",
      order: ["linux", "windows", "macos"],
    };
  }

  return {
    isMobile: false,
    detectedDesktop: "windows",
    order: ["windows", "macos", "linux"],
  };
}
