import { Capacitor } from "@capacitor/core";
import { Haptics, ImpactStyle } from "@capacitor/haptics";

export async function triggerTapHaptic(enabled: boolean): Promise<void> {
  if (!enabled) return;
  if (Capacitor.isNativePlatform()) {
    try {
      await Haptics.impact({ style: ImpactStyle.Light });
    } catch {
      // Ignore haptics errors on unsupported hardware
    }
    return;
  }
  try {
    navigator.vibrate?.(6);
  } catch {
    // Ignore on browsers without Vibration API
  }
}

export async function triggerHoldCompleteHaptic(enabled: boolean): Promise<void> {
  if (!enabled) return;
  if (Capacitor.isNativePlatform()) {
    try {
      await Haptics.impact({ style: ImpactStyle.Medium });
    } catch {
      // Ignore haptics errors on unsupported hardware
    }
    return;
  }
  try {
    navigator.vibrate?.(14);
  } catch {
    // Ignore on browsers without Vibration API
  }
}
