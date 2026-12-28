import { Capacitor, registerPlugin } from "@capacitor/core";

export interface PlayIntegrityNativePlugin {
  requestIntegrityToken(options: { nonce: string }): Promise<{ token: string }>;
}

const NativePlayIntegrity =
  registerPlugin<PlayIntegrityNativePlugin>("PlayIntegrityPlugin");

export async function requestPlayIntegrityToken(nonce: string): Promise<string> {
  if (!Capacitor.isNativePlatform()) {
    throw new Error(
      "Play Integrity attestation is only available on Android release builds.",
    );
  }
  const result = await NativePlayIntegrity.requestIntegrityToken({ nonce });
  if (!result?.token) {
    throw new Error("Play Integrity did not return a verification token.");
  }
  return result.token;
}
