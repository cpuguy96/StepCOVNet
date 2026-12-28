import { Capacitor } from "@capacitor/core";
import { Directory, Filesystem } from "@capacitor/filesystem";
import { Share } from "@capacitor/share";
import { buildStepManiaZip } from "@chart/SmPackager";
import type { LibrarySong } from "../types/song";
import { libraryStore, uint8ArrayToBase64 } from "./libraryStore";

async function fetchAssetBytes(url: string | undefined): Promise<Uint8Array | null> {
  if (!url) return null;
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    return new Uint8Array(await res.arrayBuffer());
  } catch {
    return null;
  }
}

export async function exportSongAsSmZip(song: LibrarySong): Promise<string> {
  let audioData: Uint8Array | null = null;
  let bannerData: Uint8Array | null = null;
  let backgroundData: Uint8Array | null = null;
  let jacketData: Uint8Array | null = null;

  if (song.isStarter) {
    [audioData, bannerData, backgroundData] = await Promise.all([
      fetchAssetBytes(song.audioUrl),
      fetchAssetBytes(song.bannerUrl),
      fetchAssetBytes(song.backgroundUrl),
    ]);
  } else {
    const blobs = await libraryStore.loadUserSongExportBlobs(song.id);
    audioData = blobs.audioBytes;
    bannerData = blobs.bannerBytes;
    backgroundData = blobs.backgroundBytes;
    jacketData = blobs.jacketBytes;
  }

  if (!audioData || audioData.byteLength === 0) {
    throw new Error("Could not read song audio for export.");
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
    await Share.share({
      title: song.title,
      text: `StepMania chart exported from StepCOVNet: ${song.title}`,
      url: written.uri,
      dialogTitle: "Export .sm ZIP",
    });
    return zipFilename;
  }

  const url = URL.createObjectURL(zipBlob);
  const a = document.createElement("a");
  a.href = url;
  a.download = zipFilename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
  return zipFilename;
}
