import type { LetterGrade } from "@chart/GameEngine";
import type { DifficultyName } from "@chart/SmParser";

export type TabId = "library" | "generate" | "settings";

export interface StarterTrackCredit {
  id: string;
  title: string;
  genre: string;
  bpm: number;
  durationSec: number;
  audioUrl: string;
  smUrl: string;
  bannerUrl: string;
  backgroundUrl: string;
  jacketUrl?: string;
  license: string;
}

export interface DifficultyBadge {
  difficulty: DifficultyName;
  meter: number;
}

export interface PersonalBest {
  bestAccuracy: number;
  bestGrade: LetterGrade;
  bestMaxCombo: number;
  updatedAt: number;
}

export interface UserSongMeta {
  id: string;
  title: string;
  artist?: string;
  bpm: number;
  durationSec: number;
  audioFilename: string;
  audioExt: string;
  audioSizeBytes: number;
  difficulties: DifficultyBadge[];
  hasBanner: boolean;
  hasBackground: boolean;
  hasJacket: boolean;
  jacketFilename?: string;
  createdAt: number;
}

export interface LibrarySong {
  id: string;
  title: string;
  subtitle: string;
  bpm: number;
  durationSec: number;
  isStarter: boolean;
  audioUrl: string;
  audioFilename: string;
  bannerUrl?: string;
  backgroundUrl?: string;
  jacketUrl?: string;
  difficulties: DifficultyBadge[];
  smText: string;
  audioSizeBytes?: number;
  license?: string;
  hasJacket?: boolean;
  jacketFilename?: string;
  createdAt?: number;
}

export interface PendingJobRecord {
  jobId: string;
  localAudioPath: string;
  audioFilename: string;
  audioMimeType: string;
  audioSizeBytes: number;
  title: string;
  artist?: string;
  customJacketPath?: string;
  customJacketFilename?: string;
  createdAt: number;
}

export interface AppSettings {
  audioOffsetMs: number;
  hapticsEnabled: boolean;
  scrollDirection: ScrollDirection;
  scrollSpeed: number;
}

export type ScrollDirection = "down" | "up";

export interface PlayLaunchConfig {
  difficulty: DifficultyName;
  scrollSpeed: number;
  scrollDirection: ScrollDirection;
  autoplay: boolean;
}
