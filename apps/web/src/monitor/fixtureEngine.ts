// Recorded poses instead of MediaPipe, for the end-to-end test (M5-11): the test puts a
// fixture on `window.__SG_POSE_FIXTURE__` and plays a blank video of the same length, so
// everything after pose estimation (streaming, scoring, alerts, events) runs for real.
// Without a fixture on the window the app always uses MediaPipe.
import type { PoseEngine } from "./poseEngine";
import type { PoseResult } from "./poseOptions";

export interface PoseFixtureFrame {
  t_ms: number;
  /** [33, 3] normalised x, y, z; null where no person was detected. */
  landmarks: number[][] | null;
  visibility: number[] | null;
}

export interface PoseFixture {
  name: string;
  frames: PoseFixtureFrame[];
}

declare global {
  interface Window {
    __SG_POSE_FIXTURE__?: PoseFixture;
  }
}

/** Frames further than this from a fixture frame have no pose. */
const MAX_GAP_MS = 50;

/** The fixture frame closest to `t_ms` (frames sorted by time), or null if none is near. */
export function nearestFrame(frames: PoseFixtureFrame[], t_ms: number): PoseFixtureFrame | null {
  let lo = 0;
  let hi = frames.length - 1;
  if (hi < 0) return null;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid]!.t_ms < t_ms) lo = mid + 1;
    else hi = mid;
  }
  const after = frames[lo]!;
  const before = lo > 0 ? frames[lo - 1]! : after;
  const best = t_ms - before.t_ms <= after.t_ms - t_ms ? before : after;
  return Math.abs(best.t_ms - t_ms) <= MAX_GAP_MS ? best : null;
}

export class FixtureEngine implements PoseEngine {
  readonly delegate = "CPU" as const;
  readonly where = "fixture" as const;

  /** Reads the window's fixture on every frame, so a test can swap it between runs. */
  detect(_video: HTMLVideoElement, t_ms: number): Promise<PoseResult> {
    const frame = nearestFrame(window.__SG_POSE_FIXTURE__?.frames ?? [], t_ms);
    return Promise.resolve({
      t_ms,
      landmarks: frame?.landmarks ?? null,
      visibility: frame?.visibility ?? null,
      inferenceMs: 0,
    });
  }

  close(): void {}
}
