import { describe, expect, it } from "vitest";

import type { MediaAsset } from "../types";
import { countOwnCutawayVideos } from "./brollSources";

function asset(
  id: string,
  overrides: Partial<MediaAsset> = {},
): MediaAsset {
  return {
    id,
    project_id: "p1",
    media_type: "video",
    filename: `${id}.mp4`,
    storage_path: `/uploads/${id}.mp4`,
    duration_sec: 10,
    ...overrides,
  };
}

describe("countOwnCutawayVideos", () => {
  it("excludes the transcribed main video and stock imports", () => {
    const media = [
      asset("main"),
      asset("stock", { source_type: "pexels_video" }),
    ];
    expect(countOwnCutawayVideos(media, "main")).toBe(0);
  });

  it("counts the user's own extra video uploads", () => {
    const media = [
      asset("main"),
      asset("cut1"),
      asset("cut2", { source_type: null }),
      asset("music", { media_type: "audio" }),
    ];
    expect(countOwnCutawayVideos(media, "main")).toBe(2);
  });
});
