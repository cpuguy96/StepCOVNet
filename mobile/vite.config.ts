import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import { transform } from "esbuild";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";

const mobileRoot = import.meta.dirname;
const sharedChartDir = path.resolve(mobileRoot, "../web/src/components/chart");
const sharedStylesDir = path.resolve(mobileRoot, "../web/src/styles");
const isReleaseBuild = process.env.VITE_RELEASE_BUILD === "true";

/**
 * Transforms shared chart sources imported from ../web/src/components/chart/
 * using mobile's own TypeScript settings, avoiding a lookup into web/tsconfig.json
 * (which extends astro/tsconfigs/strict and fails when web/node_modules is absent).
 */
function sharedChartTransformPlugin(): Plugin {
  return {
    name: "stepcovnet-shared-chart-transform",
    enforce: "pre",
    async transform(code, id) {
      const cleanId = id.split("?")[0];
      if (!cleanId.startsWith(sharedChartDir + path.sep)) return null;
      if (!cleanId.endsWith(".ts") && !cleanId.endsWith(".tsx")) return null;
      const result = await transform(code, {
        loader: cleanId.endsWith(".tsx") ? "tsx" : "ts",
        sourcefile: cleanId,
        target: "es2022",
        jsx: "automatic",
        format: "esm",
        sourcemap: true,
        tsconfigRaw: {
          compilerOptions: {
            target: "ES2022",
            jsx: "react-jsx",
            strict: true,
            isolatedModules: true,
            useDefineForClassFields: true,
          },
        },
      });
      return { code: result.code, map: result.map };
    },
  };
}

export default defineConfig({
  base: "./",
  plugins: [sharedChartTransformPlugin(), tailwindcss()],
  esbuild: {
    jsx: "automatic",
    exclude: [path.resolve(sharedChartDir, "**/*")],
  },
  define: isReleaseBuild
    ? {
        "import.meta.env.VITE_RELEASE_BUILD": JSON.stringify("true"),
        "import.meta.env.VITE_MOBILE_DEV_SECRET": JSON.stringify(""),
      }
    : {},
  resolve: {
    dedupe: ["react", "react-dom", "jszip"],
    alias: {
      "@chart": sharedChartDir,
      react: path.resolve(mobileRoot, "node_modules/react"),
      "react-dom": path.resolve(mobileRoot, "node_modules/react-dom"),
      jszip: path.resolve(mobileRoot, "node_modules/jszip"),
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    assetsDir: "assets",
    target: "es2022",
    sourcemap: false,
  },
  server: {
    host: "127.0.0.1",
    port: 5175,
    fs: {
      allow: [mobileRoot, sharedChartDir, sharedStylesDir],
    },
  },
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
  },
});
