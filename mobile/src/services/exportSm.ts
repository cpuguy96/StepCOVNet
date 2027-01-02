import { Capacitor } from "@capacitor/core";
import { Directory, Filesystem } from "@capacitor/filesystem";
import { Share } from "@capacitor/share";
import { buildStepManiaZip } from "@chart/SmPackager";
import type { LibrarySong } from "../types/song";
import { libraryStore, uint8ArrayToBase64 } from "./libraryStore";
import { UserFacingError } from "./userError";

async function fetchAssetBytes(url: string | undefined): Promise<Uint8Array | null> {
  if (!url) return null;
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    const bytes = new Uint8Array(await res.arrayBuffer());
    return bytes.byteLength > 0 ? bytes : null;
  } catch {
    return null;
  }
}

export function isShareCanceledError(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  const rec = err as { name?: unknown; message?: unknown };
  const name = typeof rec.name === "string" ? rec.name.toLowerCase() : "";
  const message = typeof rec.message === "string" ? rec.message.toLowerCase() : "";
  return (
    name === "aborterror" ||
    message.includes("share canceled") ||
    message.includes("share cancelled") ||
    message.includes("user canceled") ||
    message.includes("user cancelled") ||
    message === "canceled" ||
    message === "cancelled"
  );
}

export async function exportSongAsSmZip(song: LibrarySong): Promise<string | null> {
  let audioData: Uint8Array | null = null;
  let bannerData: Uint8Array | null = null;
  let backgroundData: Uint8Array | null = null;
  let jacketData: Uint8Array | null = null;

  if (song.isStarter) {
    [audioData, bannerData, backgroundData, jacketData] = await Promise.all([
      fetchAssetBytes(song.audioUrl),
      fetchAssetBytes(song.bannerUrl),
      fetchAssetBytes(song.backgroundUrl),
      fetchAssetBytes(song.jacketUrl),
    ]);
  } else {
    const blobs = await libraryStore.loadUserSongExportBlobs(song.id);
    audioData = blobs.audioBytes;
    bannerData = blobs.bannerBytes;
    backgroundData = blobs.backgroundBytes;
    jacketData = blobs.jacketBytes;
  }

  if (!audioData || audioData.byteLength === 0) {
    throw new UserFacingError("Could not read song audio for export.");
  }

  const { zipBlob, zipFilename } = await buildStepManiaZip({
    title: song.title,
    smText: song.smText,
    audioData,
    audioFilename: song.audioFilename,
    bannerData,
    backgroundData,
    jacketData,
    jacketFilename: song.jacketFilename,
  });

  if (Capacitor.isNativePlatform()) {
    const zipBytes = new Uint8Array(await zipBlob.arrayBuffer());
    const written = await Filesystem.writeFile({
      path: zipFilename,
      data: uint8ArrayToBase64(zipBytes),
      directory: Directory.Cache,
      recursive: true,
    });
    try {
      await Share.share({
        title: song.title,
        text: `StepMania chart exported from StepCOVNet: ${song.title}`,
        url: written.uri,
        dialogTitle: "Export Chart (.zip)",
      });
    } catch (err) {
      if (isShareCanceledError(err)) {
        return null;
      }
      throw err;
    }
    return zipFilename;
  }

  const url = URL.createObjectURL(zipBlob);
  const a = document.createElement("a");
  a.href = url;
  a.download = zipFilename;
  a.style.display = "none";
  document.body.appendChild(a);
  try {
    a.click();
  } finally {
    if (a.parentNode) {
      a.parentNode.removeChild(a);
    }
    window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
  }
  return zipFilename;
}
