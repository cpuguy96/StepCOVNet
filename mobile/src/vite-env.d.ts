/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_BASE_URL?: string;
  readonly VITE_RELEASE_BUILD?: string;
  readonly VITE_MOBILE_DEV_SECRET?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
