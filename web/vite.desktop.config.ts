import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

const desktopRoot = path.resolve(import.meta.dirname, "desktop");
const outDir = path.resolve(
  import.meta.dirname,
  "..",
  "src",
  "stepcovnet",
  "generator",
  "desktop_ui_dist",
);

export default defineConfig({
  root: desktopRoot,
  base: "./",
  plugins: [tailwindcss()],
  oxc: {
    jsx: {
      runtime: "automatic",
    },
  },
  build: {
    outDir,
    emptyOutDir: true,
    assetsDir: "assets",
    target: "es2022",
    sourcemap: false,
  },
  server: {
    host: "127.0.0.1",
    port: 5174,
  },
});
