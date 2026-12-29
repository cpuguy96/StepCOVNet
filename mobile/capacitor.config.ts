import type { CapacitorConfig } from "@capacitor/cli";

const config: CapacitorConfig = {
  appId: "net.stepcov.app",
  appName: "StepCOVNet",
  webDir: "dist",
  server: {
    androidScheme: "https",
  },
  plugins: {
    ScreenOrientation: {
      defaultOrientation: "portrait",
    },
    SystemBars: {
      style: "DARK",
      insetsHandling: "css",
      initialViewportFitValueHint: "cover",
    },
  },
};

export default config;
