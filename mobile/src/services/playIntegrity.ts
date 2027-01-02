import { Capacitor, registerPlugin } from "@capacitor/core";

export interface PlayIntegrityNativePlugin {
  requestIntegrityToken(options: { nonce: string }): Promise<{ token: string }>;
}

const NativePlayIntegrity =
  registerPlugin<PlayIntegrityNativePlugin>("PlayIntegrityPlugin");

export async function requestPlayIntegrityToken(nonce: string): Promise<string> {
  if (!Capacitor.isNativePlatform()) {
    throw new Error(
      "App verification is only available on Android builds.",
    );
  }
  const result = await NativePlayIntegrity.requestIntegrityToken({ nonce });
  if (typeof result?.token !== "string" || !result.token.trim()) {
    throw new Error("Could not verify the app. Please try again.");
  }
  return result.token.trim();
}
