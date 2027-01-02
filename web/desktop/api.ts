import type {
  AccelerationBackend,
  AccelerationEvent,
  AppUpdateInfo,
  BootstrapPayload,
  ChartPayload,
  ConsoleLogEntry,
  ConsoleLogsSnapshot,
  DesktopPrefs,
  DesktopSettings,
  HardwareInfo,
  JobSnapshot,
  ModelDownloadEvent,
  ModelsOverview,
  PolishPayload,
  QualityPreset,
  QueueSnapshot,
  SessionInfo,
  TrackMetadata,
} from "./types";

export const TOKEN_HEADER = "X-StepCOVNet-Token";

export class ApiError extends Error {
  readonly status: number;
  readonly body: Record<string, unknown> | null;

  constructor(
    status: number,
    message: string,
    body: Record<string, unknown> | null = null,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
  }
}

let overrideToken: string | null = null;

export function setApiToken(token: string | null): void {
  overrideToken = token;
}

export function getApiToken(): string {
  if (overrideToken !== null) return overrideToken;
  if (typeof window !== "undefined" && typeof window.__STEPCOVNET_TOKEN__ === "string") {
    return window.__STEPCOVNET_TOKEN__;
  }
  return "";
}

export function withTokenQuery(url: string, token: string = getApiToken()): string {
  if (!token || !url) return url;
  if (url.startsWith("blob:") || url.startsWith("data:")) return url;
  if (/[?&]token=/.test(url)) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}token=${encodeURIComponent(token)}`;
}

export function buildAuthHeaders(extra?: Record<string, string>): Record<string, string> {
  const token = getApiToken();
  const headers: Record<string, string> = { ...extra };
  if (token) {
    headers[TOKEN_HEADER] = token;
  }
  return headers;
}

async function apiRequest<T>(
  path: string,
  options: { method?: "GET" | "POST"; body?: unknown } = {},
): Promise<T> {
  const method = options.method ?? "GET";
  const hasBody = options.body !== undefined;
  const headers = buildAuthHeaders(
    hasBody ? { "Content-Type": "application/json" } : undefined,
  );
  const res = await fetch(path, {
    method,
    headers,
    body: hasBody ? JSON.stringify(options.body) : undefined,
  });
  const text = await res.text();
  const contentType = res.headers.get("content-type") || "";
  const looksLikeHtml =
    contentType.toLowerCase().includes("text/html") ||
    /^\s*<(?:!doctype|html|head|body)\b/i.test(text);
  let parsed: unknown = null;
  if (text && !looksLikeHtml) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
  }
  if (!res.ok) {
    if (res.status === 401 && typeof window !== "undefined") {
      try {
        const now = Date.now();
        const last = Number(window.sessionStorage.getItem("sc_last_401_reload") || "0");
        if (!Number.isFinite(last) || now - last > 3000) {
          window.sessionStorage.setItem("sc_last_401_reload", String(now));
          window.location.reload();
        }
      } catch {
        // Ignore storage restrictions in non-browser tests
      }
    }
    const errObj =
      parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : null;
    const msg =
      (typeof errObj?.error === "string" && errObj.error) ||
      (typeof errObj?.message === "string" && errObj.message) ||
      (looksLikeHtml
        ? "Could not reach the StepCOVNet app engine. Try restarting the app."
        : "Could not complete that action. Please try again.");
    throw new ApiError(res.status, msg, errObj);
  }
  if (looksLikeHtml) {
    throw new ApiError(
      res.status,
      "Could not reach the StepCOVNet app engine. Try restarting the app.",
      null,
    );
  }
  return parsed as T;
}

export function getBootstrap(): Promise<BootstrapPayload> {
  return apiRequest<BootstrapPayload>("/api/bootstrap");
}

export function savePrefs(
  patch: Partial<Omit<DesktopPrefs, "settings">> & { settings?: Partial<DesktopSettings> },
): Promise<DesktopPrefs> {
  return apiRequest<DesktopPrefs>("/api/prefs", { method: "POST", body: patch });
}

export function inspectTrack(audioPath: string): Promise<TrackMetadata> {
  return apiRequest<TrackMetadata>("/api/track/inspect", {
    method: "POST",
    body: { audio_path: audioPath },
  });
}

export interface StartJobPayload {
  audio_path: string;
  output_dir?: string;
  title?: string;
  artist?: string;
  subtitle?: string;
  pack_name?: string;
  settings?: Partial<DesktopSettings>;
  turnstile_token?: string;
}

export function startGenerationJob(
  payload: StartJobPayload,
): Promise<{ job_id: string; job: JobSnapshot }> {
  if (!payload.audio_path.trim()) {
    return Promise.reject(new ApiError(400, "Track required"));
  }
  return apiRequest<{ job_id: string; job: JobSnapshot }>("/api/jobs", {
    method: "POST",
    body: { ...payload, output_dir: payload.output_dir?.trim() ?? "" },
  });
}

export function cancelJob(jobId: string): Promise<{ ok: boolean; job: JobSnapshot }> {
  return apiRequest<{ ok: boolean; job: JobSnapshot }>(
    `/api/jobs/${encodeURIComponent(jobId)}/cancel`,
    { method: "POST" },
  );
}

export function polishChart(chartId: string, payload: PolishPayload): Promise<ChartPayload> {
  return apiRequest<ChartPayload>(`/api/charts/${encodeURIComponent(chartId)}/polish`, {
    method: "POST",
    body: payload,
  });
}

export function saveChartToFolder(
  chartId: string,
  outputDir: string,
  exportSongFolder?: boolean,
): Promise<ChartPayload> {
  if (!outputDir.trim()) {
    return Promise.reject(new ApiError(400, "Output folder required"));
  }
  return apiRequest<ChartPayload>(`/api/charts/${encodeURIComponent(chartId)}/save`, {
    method: "POST",
    body: {
      output_dir: outputDir.trim(),
      ...(exportSongFolder !== undefined
        ? { export_song_folder: exportSongFolder }
        : {}),
    },
  });
}

export function openChartFromDisk(
  chartId: string,
): Promise<{ ok: boolean; chart: ChartPayload }> {
  return apiRequest<{ ok: boolean; chart: ChartPayload }>(
    `/api/charts/${encodeURIComponent(chartId)}/open`,
    { method: "POST" },
  );
}

export function removeRecentChart(
  chartId: string,
): Promise<{ ok: boolean; removed: boolean }> {
  return apiRequest<{ ok: boolean; removed: boolean }>(
    `/api/recent/${encodeURIComponent(chartId)}/remove`,
    { method: "POST" },
  );
}

export function clearRecentCharts(): Promise<{ ok: boolean; removed: number }> {
  return apiRequest<{ ok: boolean; removed: number }>("/api/recent/clear", {
    method: "POST",
  });
}

export function exportChartZip(
  chartId: string,
  destPath: string,
): Promise<{ ok: boolean; zip_path: string }> {
  return apiRequest<{ ok: boolean; zip_path: string }>(
    `/api/charts/${encodeURIComponent(chartId)}/export-zip`,
    { method: "POST", body: { dest_path: destPath } },
  );
}

export function getQueue(): Promise<QueueSnapshot> {
  return apiRequest<QueueSnapshot>("/api/queue");
}

export function addToQueue(
  paths: string[],
  extra?: { pack_name?: string; output_dir?: string },
): Promise<QueueSnapshot> {
  return apiRequest<QueueSnapshot>("/api/queue/add", {
    method: "POST",
    body: { paths, ...extra },
  });
}

export function startQueue(payload: {
  pack_name?: string;
  output_dir: string;
  settings?: Partial<DesktopSettings>;
}): Promise<QueueSnapshot> {
  if (!payload.output_dir.trim()) {
    return Promise.reject(new ApiError(400, "Output folder required"));
  }
  return apiRequest<QueueSnapshot>("/api/queue/start", { method: "POST", body: payload });
}

export function pauseQueue(): Promise<QueueSnapshot> {
  return apiRequest<QueueSnapshot>("/api/queue/pause", { method: "POST" });
}

export function cancelQueue(): Promise<QueueSnapshot> {
  return apiRequest<QueueSnapshot>("/api/queue/cancel", { method: "POST" });
}

export function retryQueueItem(itemId: string): Promise<QueueSnapshot> {
  return apiRequest<QueueSnapshot>(`/api/queue/retry/${encodeURIComponent(itemId)}`, {
    method: "POST",
  });
}

export function removeQueueItem(itemId: string): Promise<QueueSnapshot> {
  return apiRequest<QueueSnapshot>(`/api/queue/remove/${encodeURIComponent(itemId)}`, {
    method: "POST",
  });
}

export function clearQueue(): Promise<QueueSnapshot> {
  return apiRequest<QueueSnapshot>("/api/queue/clear", { method: "POST" });
}

export function getModelsOverview(): Promise<ModelsOverview> {
  return apiRequest<ModelsOverview>("/api/models");
}

export function startModelDownload(
  preset: QualityPreset,
): Promise<{ download_id: string; status: string }> {
  return apiRequest<{ download_id: string; status: string }>("/api/models/download", {
    method: "POST",
    body: { preset },
  });
}

export function startAccelerationSwitch(
  backend: AccelerationBackend,
  options?: { download_preset?: "fast" | "champion" },
): Promise<AccelerationEvent> {
  return apiRequest<AccelerationEvent>("/api/models/acceleration", {
    method: "POST",
    body: {
      backend,
      ...(options?.download_preset
        ? { download_preset: options.download_preset }
        : {}),
    },
  });
}

export function importModelsFolder(
  folderPath: string,
): Promise<{ ok: boolean; imported_files: number; models: ModelsOverview }> {
  return apiRequest<{ ok: boolean; imported_files: number; models: ModelsOverview }>(
    "/api/models/import",
    { method: "POST", body: { folder_path: folderPath } },
  );
}

export function unloadModels(): Promise<{
  ok: boolean;
  session: SessionInfo;
  models: ModelsOverview;
}> {
  return apiRequest<{ ok: boolean; session: SessionInfo; models: ModelsOverview }>(
    "/api/models/unload",
    { method: "POST" },
  );
}

export function clearModelCache(): Promise<{
  ok: boolean;
  removed_files: number;
  models: ModelsOverview;
  recent_charts?: ChartPayload[];
  pruned_chart_ids?: string[];
}> {
  return apiRequest<{
    ok: boolean;
    removed_files: number;
    models: ModelsOverview;
    recent_charts?: ChartPayload[];
    pruned_chart_ids?: string[];
  }>("/api/models/cache/clear", { method: "POST" });
}

export function removeInstalledModels(
  preset: "fast" | "champion" | "encoders" | "all",
): Promise<{
  ok: boolean;
  removed_files: number;
  freed_bytes: number;
  models: ModelsOverview;
}> {
  return apiRequest<{
    ok: boolean;
    removed_files: number;
    freed_bytes: number;
    models: ModelsOverview;
  }>("/api/models/remove", {
    method: "POST",
    body: { preset },
  });
}

export function revealSystemPath(targetPath: string): Promise<{ ok: boolean }> {
  return apiRequest<{ ok: boolean }>("/api/system/reveal", {
    method: "POST",
    body: { path: targetPath },
  });
}

export function previewImageFile(
  imagePath: string,
): Promise<{ ok: boolean; url: string; filename: string }> {
  return apiRequest<{ ok: boolean; url: string; filename: string }>(
    "/api/media/preview",
    {
      method: "POST",
      body: { path: imagePath },
    },
  );
}

export function getAppUpdateStatus(force: boolean = false): Promise<AppUpdateInfo> {
  return apiRequest<AppUpdateInfo>(force ? "/api/updates?force=1" : "/api/updates");
}

export function openExternalUrl(url: string): Promise<{ ok: boolean }> {
  return apiRequest<{ ok: boolean }>("/api/system/open-url", {
    method: "POST",
    body: { url },
  });
}

export function getConsoleLogs(afterSeq: number = 0): Promise<ConsoleLogsSnapshot> {
  const qs = afterSeq > 0 ? `?after=${encodeURIComponent(String(afterSeq))}` : "";
  return apiRequest<ConsoleLogsSnapshot>(`/api/logs${qs}`);
}

export function clearConsoleLogs(): Promise<{ ok: boolean }> {
  return apiRequest<{ ok: boolean }>("/api/logs/clear", { method: "POST" });
}

export function subscribeConsoleLogEvents(
  onSnapshot: (snap: ConsoleLogsSnapshot) => void,
  onEntry: (entry: ConsoleLogEntry) => void,
  onCleared: () => void,
  onError?: () => void,
): () => void {
  return subscribeSse<unknown>(
    "/api/logs/events",
    ["snapshot", "log", "cleared"],
    (data, eventName) => {
      if (eventName === "snapshot") {
        onSnapshot(data as ConsoleLogsSnapshot);
      } else if (eventName === "log") {
        onEntry(data as ConsoleLogEntry);
      } else if (eventName === "cleared") {
        onCleared();
      }
    },
    onError,
  );
}

export function subscribeSse<T>(
  url: string,
  eventNames: readonly string[],
  onEvent: (data: T, eventName: string) => void,
  onError?: () => void,
): () => void {
  const authedUrl = withTokenQuery(url);
  const es = new EventSource(authedUrl);
  const dispatch = (name: string) => (ev: MessageEvent<string>) => {
    try {
      onEvent(JSON.parse(ev.data) as T, name);
    } catch {
      // Ignore heartbeat / non-JSON SSE frames
    }
  };
  es.onmessage = dispatch("message");
  for (const name of eventNames) {
    es.addEventListener(name, dispatch(name) as EventListener);
  }
  es.onerror = () => {
    onError?.();
  };
  return () => {
    es.close();
  };
}

export function subscribeJobEvents(
  jobId: string,
  onEvent: (ev: JobSnapshot) => void,
  onError?: () => void,
): () => void {
  return subscribeSse<JobSnapshot>(
    `/api/jobs/${encodeURIComponent(jobId)}/events`,
    ["stage", "progress", "heartbeat", "done", "error", "cancelled"],
    onEvent,
    onError,
  );
}

export function subscribeQueueEvents(
  onEvent: (state: QueueSnapshot) => void,
  onError?: () => void,
): () => void {
  return subscribeSse<QueueSnapshot>(
    "/api/queue/events",
    ["queue"],
    onEvent,
    onError,
  );
}

export function subscribeDownloadEvents(
  downloadId: string,
  onEvent: (ev: ModelDownloadEvent) => void,
  onError?: () => void,
): () => void {
  return subscribeSse<ModelDownloadEvent>(
    `/api/models/download/${encodeURIComponent(downloadId)}/events`,
    ["download", "progress", "done", "error", "cancelled"],
    onEvent,
    onError,
  );
}

export function subscribeAccelerationEvents(
  opId: string,
  onEvent: (ev: AccelerationEvent) => void,
  onError?: () => void,
): () => void {
  return subscribeSse<AccelerationEvent>(
    `/api/models/acceleration/${encodeURIComponent(opId)}/events`,
    ["acceleration", "done", "error"],
    onEvent,
    onError,
  );
}

function getNativeApi() {
  return typeof window !== "undefined" ? window.pywebview?.api : undefined;
}

export function hasNativeBridge(): boolean {
  return Boolean(getNativeApi());
}

let nativeDialogInFlight = false;

async function withSingleNativeDialog<T>(
  fn: () => Promise<T>,
  busyFallback: T,
): Promise<T> {
  if (nativeDialogInFlight) {
    return busyFallback;
  }
  nativeDialogInFlight = true;
  try {
    return await fn();
  } finally {
    nativeDialogInFlight = false;
  }
}

export function isNativeDialogOpen(): boolean {
  return nativeDialogInFlight;
}

export function pickAudioFileNative(): Promise<string | null> {
  return withSingleNativeDialog(async () => {
    const api = getNativeApi();
    if (api?.pick_audio_file) {
      const res = await api.pick_audio_file();
      return typeof res === "string" && res.trim() ? res : null;
    }
    const res = await apiRequest<{ path: string }>("/api/dialogs/pick-file", {
      method: "POST",
      body: { kind: "audio", title: "Select Audio File" },
    });
    return res.path?.trim() ? res.path : null;
  }, null);
}

export function pickAudioFilesNative(): Promise<string[]> {
  return withSingleNativeDialog(async () => {
    const api = getNativeApi();
    if (api?.pick_audio_files) {
      const res = await api.pick_audio_files();
      return Array.isArray(res) ? res.filter((p) => typeof p === "string" && p.trim()) : [];
    }
    const res = await apiRequest<{ paths: string[] }>("/api/dialogs/pick-files", {
      method: "POST",
      body: { kind: "audio", title: "Select Audio Files" },
    });
    return Array.isArray(res.paths)
      ? res.paths.filter((p) => typeof p === "string" && p.trim())
      : [];
  }, []);
}

export function pickFolderNative(title?: string): Promise<string | null> {
  return withSingleNativeDialog(async () => {
    const api = getNativeApi();
    if (api?.pick_folder) {
      const res = await api.pick_folder(title);
      return typeof res === "string" && res.trim() ? res : null;
    }
    const res = await apiRequest<{ path: string }>("/api/dialogs/pick-folder", {
      method: "POST",
      body: { title: title || "Select Output Folder" },
    });
    return res.path?.trim() ? res.path : null;
  }, null);
}

export function pickModelFileNative(): Promise<string | null> {
  return withSingleNativeDialog(async () => {
    const api = getNativeApi();
    if (api?.pick_model_file) {
      const res = await api.pick_model_file();
      return typeof res === "string" && res.trim() ? res : null;
    }
    const res = await apiRequest<{ path: string }>("/api/dialogs/pick-file", {
      method: "POST",
      body: { kind: "model", title: "Select Model (.pt)" },
    });
    return res.path?.trim() ? res.path : null;
  }, null);
}

export function pickImageFileNative(
  title: string = "Select Cover Image",
): Promise<string | null> {
  return withSingleNativeDialog(async () => {
    const api = getNativeApi();
    if (api?.pick_image_file) {
      const res = await api.pick_image_file();
      return typeof res === "string" && res.trim() ? res : null;
    }
    const res = await apiRequest<{ path: string }>("/api/dialogs/pick-file", {
      method: "POST",
      body: { kind: "image", title },
    });
    return res.path?.trim() ? res.path : null;
  }, null);
}

export function saveZipDialogNative(defaultName?: string): Promise<string | null> {
  return withSingleNativeDialog(async () => {
    const api = getNativeApi();
    if (api?.save_zip_dialog) {
      const res = await api.save_zip_dialog(defaultName);
      return typeof res === "string" && res.trim() ? res : null;
    }
    const res = await apiRequest<{ path: string }>("/api/dialogs/save-zip", {
      method: "POST",
      body: { default_name: defaultName || "chart.zip" },
    });
    return res.path?.trim() ? res.path : null;
  }, null);
}

export async function revealPathNative(targetPath: string): Promise<boolean> {
  const api = getNativeApi();
  if (api?.reveal_path) {
    const res = await api.reveal_path(targetPath);
    return Boolean(res?.ok);
  }
  try {
    const res = await revealSystemPath(targetPath);
    return Boolean(res.ok);
  } catch {
    return false;
  }
}

export function listenForNativeFileDrops(onPaths: (paths: string[]) => void): () => void {
  const handler = (ev: Event) => {
    const detail = (ev as CustomEvent<{ paths?: string[]; media_ids?: string[] } | string[]>).detail;
    const raw = Array.isArray(detail) ? detail : detail?.paths;
    if (!Array.isArray(raw)) return;
    const clean = raw.filter((p): p is string => typeof p === "string" && p.trim().length > 0);
    if (clean.length > 0) onPaths(clean);
  };
  window.addEventListener("stepcovnet:files-dropped", handler);
  return () => window.removeEventListener("stepcovnet:files-dropped", handler);
}

/** Pure helper: extract filename basename from a POSIX or Windows path. */
export function basename(filePath: string): string {
  const parts = filePath.split(/[\\/]/);
  return parts[parts.length - 1] || filePath;
}

/** Pure helper: adjust `.sm` offset seconds by a signed millisecond delta. */
export function computeAdjustedOffsetSec(currentOffsetSec: number, deltaMs: number): number {
  const next = currentOffsetSec + deltaMs / 1000;
  return Math.round(next * 1000) / 1000;
}

/** Pure helper: format signed offset in milliseconds for compact UI readouts. */
export function formatOffsetMs(offsetSec: number): string {
  const ms = Math.round(offsetSec * 1000);
  if (Object.is(ms, -0) || ms === 0) return "+0 ms";
  return ms > 0 ? `+${ms} ms` : `${ms} ms`;
}

/** Pure helper: format byte count cleanly for disk readouts. */
export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
  const mb = bytes / (1024 * 1024);
  if (mb < 1024) return `${mb.toFixed(mb < 10 ? 1 : 0)} MB`;
  return `${(mb / 1024).toFixed(2)} GB`;
}

/** Pure helper: format duration seconds as M:SS. */
export function formatDurationSec(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return "0:00";
  const total = Math.floor(sec);
  const mm = Math.floor(total / 60);
  const ss = String(total % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

/** Pure helper: Studio generation only requires a track (output folder optional). */
export function canStartGeneration(trackPath: string): boolean {
  return trackPath.trim().length > 0;
}

/** Pure helper: deduplicate hardware device label prefixes across CUDA, MPS, and CPU. */
export function formatHardwareLabel(
  hardware: Pick<HardwareInfo, "device_type" | "device_name"> | null | undefined,
  options: { compact?: boolean } = {},
): string {
  if (!hardware) return "CPU";
  const typeUpper = (hardware.device_type || "cpu").trim().toUpperCase();
  const rawName = (hardware.device_name || "").trim();
  if (typeUpper === "ONLINE") {
    return options.compact ? "Online" : "Online · stepcov.net";
  }
  if (typeUpper === "CPU") {
    if (!rawName || rawName.toUpperCase() === "CPU") return "CPU";
    if (/^cpu\s*\(forced\)$/i.test(rawName)) return "CPU · Forced";
    return rawName.replace(/^CPU\s*[:·-]\s*/i, "CPU · ");
  }
  if (typeUpper === "MPS") {
    const stripped = rawName.replace(/\s*\(MPS\)\s*$/i, "").trim();
    return stripped ? `MPS · ${stripped}` : "MPS";
  }
  if (!rawName || rawName.toUpperCase() === typeUpper) {
    return typeUpper;
  }
  const displayName = options.compact
    ? rawName.replace(/^NVIDIA\s+/i, "")
    : rawName;
  return `${typeUpper} · ${displayName}`;
}

/** Pure helper: format GPU VRAM used/total cleanly (MB below 1 GB, GB at/above 1 GB). */
export function formatVramUsage(
  usedMb: number | null | undefined,
  totalMb: number | null | undefined,
): string {
  const fmt = (mb: number): string => {
    if (!Number.isFinite(mb) || mb <= 0) return "0 MB";
    if (mb >= 1024) return `${(mb / 1024).toFixed(1)} GB`;
    return `${Math.round(mb)} MB`;
  };
  const used = fmt(usedMb ?? 0);
  if (totalMb !== null && totalMb !== undefined && Number.isFinite(totalMb) && totalMb > 0) {
    return `${used} / ${fmt(totalMb)}`;
  }
  return used;
}
