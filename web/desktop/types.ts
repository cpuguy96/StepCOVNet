import type { DifficultyName } from "../src/components/chart/SmParser";

export type ActiveView = "studio" | "queue" | "models";

export type QualityPreset = "fast" | "champion" | "default" | "custom";

export type RunMode = "online" | "offline";

export type AccelerationBackend = "cuda" | "cpu" | "offline_cuda" | "offline_cpu";

export const ALL_DIFFICULTIES: readonly DifficultyName[] = [
  "Beginner",
  "Easy",
  "Medium",
  "Hard",
  "Challenge",
];

export type JobStageId = "audio" | "beats" | "stage1" | "stage2" | "export";

export type JobStageStatus = "pending" | "active" | "done" | "error";

export interface DesktopSettings {
  preset: QualityPreset;
  run_mode?: RunMode;
  difficulties: DifficultyName[];
  export_song_folder: boolean;
  force_cpu: boolean;
  onset_model_path: string;
  arrow_model_path: string;
  bpm: number | null;
}

export interface DesktopPrefs {
  remember_output_folder: boolean;
  saved_output_dir: string;
  walkthrough_completed: boolean;
  pending_offline_preset?: "" | "fast" | "champion";
  window_width?: number;
  window_height?: number;
  window_x?: number | null;
  window_y?: number | null;
  settings: DesktopSettings;
}

export interface HardwareInfo {
  device_type: "cuda" | "mps" | "cpu" | "online" | string;
  device_name: string;
  cuda_available: boolean;
  mps_available: boolean;
  torch_version: string;
  force_cpu: boolean;
  nvidia_gpu_name?: string | null;
  offline_engine_installed?: boolean;
  can_install_offline_engine?: boolean;
  can_install_cuda?: boolean;
  can_switch_to_cpu?: boolean;
  probing?: boolean;
}

export interface SessionInfo {
  warm_preset: string | null;
  vram_mb: number | null;
  vram_total_mb?: number | null;
  loaded: boolean;
}

export interface DiskInfo {
  app_root: string;
  presets_bytes?: number;
  external_presets_bytes?: number;
  encoders_bytes?: number;
  models_bytes: number;
  cache_bytes: number;
}

export interface TrackMetadata {
  audio_path: string;
  filename: string;
  title: string;
  subtitle: string;
  artist: string;
  genre: string;
  format: string;
  duration_sec: number;
  sample_rate: number;
  channels: number;
  audio_media_id: string;
  audio_url: string;
  cover_media_id: string | null;
  cover_url: string | null;
}

export interface GrooveRadarData {
  stream: number;
  voltage: number;
  air: number;
  freeze: number;
  chaos: number;
}

export interface DifficultySummary {
  name: DifficultyName;
  meter: number;
  steps: number;
  taps: number;
  jumps: number;
  holds: number;
  rolls: number;
  peak_nps: number;
  validity_errors?: number;
  radar: GrooveRadarData;
}

export interface ChartPayload {
  id: string;
  title: string;
  artist: string;
  subtitle: string;
  genre?: string;
  credit?: string;
  bpm: number;
  offset_sec: number;
  sample_start_sec?: number;
  sample_length_sec?: number;
  sm_path: string;
  output_dir: string;
  song_dir: string;
  audio_path: string;
  audio_url: string;
  cover_url: string | null;
  banner_url: string | null;
  bg_url: string | null;
  sm_text: string;
  preset: string;
  created_at: string;
  difficulties: DifficultySummary[];
  playability_errors?: number;
  saved?: boolean;
}

export interface JobStageState {
  id: JobStageId;
  label: string;
  status: JobStageStatus;
  progress: number;
}

export interface JobSnapshot {
  job_id: string;
  status: "running" | "done" | "error" | "cancelled";
  stage: JobStageId;
  stages: JobStageState[];
  progress: number;
  elapsed_sec: number;
  bpm: number | null;
  message: string;
  error: string | null;
  chart: ChartPayload | null;
}

export interface QueueItem {
  id: string;
  audio_path: string;
  filename: string;
  title: string;
  status: "queued" | "running" | "done" | "error" | "cancelled";
  progress: number;
  stage: JobStageId | null;
  message: string;
  error: string | null;
  chart_id: string | null;
  chart: ChartPayload | null;
}

export interface QueueSnapshot {
  status: "idle" | "running" | "paused" | "cancelled";
  pack_name: string;
  output_dir: string;
  items: QueueItem[];
}

export interface PresetStatus {
  key: QualityPreset;
  label: string;
  ready: boolean;
  available: boolean;
  ready_file_count?: number;
  description: string;
  version: string;
  mirror_available: boolean;
  file_count: number;
  total_bytes: number;
  removable_bytes?: number;
  shared_only?: boolean;
  sha_verified: boolean;
}

export interface ModelsOverview {
  hardware: HardwareInfo;
  session: SessionInfo;
  disk: DiskInfo;
  mirror_url: string | null;
  presets: PresetStatus[];
}

export interface AppUpdateInfo {
  checked: boolean;
  current_version: string;
  latest_version: string;
  update_available: boolean;
  release_url: string;
  download_url: string;
  channel: "msix" | "direct" | string;
  release_notes: string;
  checked_at: number;
  cached: boolean;
}

export interface AccelerationEvent {
  op_id: string;
  backend: AccelerationBackend | string;
  status: "running" | "relaunching" | "done" | "error";
  relaunching: boolean;
  restart_required: boolean;
  progress: number;
  message: string;
  error: string | null;
}

export interface ModelDownloadEvent {
  download_id: string;
  preset: string;
  status: "running" | "done" | "error" | "cancelled";
  progress: number;
  current_file: string;
  bytes_done: number;
  total_bytes: number | null;
  message: string;
  error: string | null;
}

export interface BootstrapPayload {
  prefs: DesktopPrefs;
  recent_charts: ChartPayload[];
  models: ModelsOverview;
  queue: QueueSnapshot;
  active_job: JobSnapshot | null;
  server_token?: string;
  cloud_api_url?: string;
  release_channel?: "stable" | "nightly";
}

export interface PolishPayload {
  offset_delta_ms?: number;
  offset_sec?: number;
  title?: string;
  artist?: string;
  subtitle?: string;
  genre?: string;
  sample_start_sec?: number;
  sample_length_sec?: number;
  cover_image_path?: string;
  clear_cover?: boolean;
  banner_image_path?: string;
  clear_banner?: boolean;
  bg_image_path?: string;
  clear_bg?: boolean;
}

export type ConsoleLogLevel = "info" | "warning" | "error";

export interface ConsoleLogEntry {
  seq: number;
  ts: number;
  stream: "stdout" | "stderr" | "system" | string;
  level: ConsoleLogLevel;
  text: string;
  progress?: boolean;
}

export interface ConsoleLogsSnapshot {
  entries: ConsoleLogEntry[];
  last_seq: number;
  total: number;
}

export interface ToastMessage {
  id: number;
  text: string;
  tone: "info" | "success" | "warning" | "error";
}

export interface NativeBridgeApi {
  pick_audio_file?: () => Promise<string>;
  pick_audio_files?: () => Promise<string[]>;
  pick_folder?: (title?: string) => Promise<string>;
  pick_model_file?: () => Promise<string>;
  pick_image_file?: () => Promise<string>;
  save_zip_dialog?: (defaultName?: string) => Promise<string>;
  reveal_path?: (targetPath: string) => Promise<{ ok: boolean; error?: string }>;
  register_dropped_paths?: (
    paths: string[],
  ) => Promise<{ paths: string[]; media_ids: string[] }>;
}

declare global {
  interface Window {
    __STEPCOVNET_TOKEN__?: string;
    __STEPCOVNET_BOOTSTRAP__?: BootstrapPayload;
    pywebview?: {
      api?: NativeBridgeApi;
    };
  }
}

export const DEFAULT_SETTINGS: DesktopSettings = {
  preset: "fast",
  run_mode: "offline",
  difficulties: [...ALL_DIFFICULTIES],
  export_song_folder: true,
  force_cpu: false,
  onset_model_path: "",
  arrow_model_path: "",
  bpm: null,
};

export const DEFAULT_PREFS: DesktopPrefs = {
  remember_output_folder: false,
  saved_output_dir: "",
  walkthrough_completed: false,
  pending_offline_preset: "",
  settings: DEFAULT_SETTINGS,
};
