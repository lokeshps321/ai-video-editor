import type { MediaAsset } from "../types";

// Videos the user uploaded as cutaways: not the transcribed main video and not
// stock clips previously imported from B-roll search. Only these justify
// skipping stock search in Fast mode.
export function countOwnCutawayVideos(
  media: MediaAsset[],
  mainAssetId: string | null | undefined,
): number {
  return media.filter(
    (asset) =>
      asset.media_type === "video" &&
      asset.id !== mainAssetId &&
      !asset.source_type,
  ).length;
}
