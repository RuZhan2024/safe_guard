import { describe, expect, it } from "vitest";

import { FixtureEngine, type PoseFixtureFrame, nearestFrame } from "./fixtureEngine";

const pose = [[0.5, 0.5, 0]];
const frames: PoseFixtureFrame[] = [0, 67, 133, 200].map((t_ms) => ({
  t_ms,
  landmarks: pose,
  visibility: [1],
}));

describe("nearestFrame", () => {
  it("picks the closest frame within 50 ms", () => {
    expect(nearestFrame(frames, 0)?.t_ms).toBe(0);
    expect(nearestFrame(frames, 70)?.t_ms).toBe(67);
    expect(nearestFrame(frames, 120)?.t_ms).toBe(133);
    expect(nearestFrame(frames, 260)).toBeNull();
    expect(nearestFrame([], 10)).toBeNull();
  });
});

describe("FixtureEngine", () => {
  it("reads the window's fixture on every call", async () => {
    const engine = new FixtureEngine();
    const video = document.createElement("video");
    expect((await engine.detect(video, 67)).landmarks).toBeNull();
    window.__SG_POSE_FIXTURE__ = { name: "t", frames };
    const res = await engine.detect(video, 67);
    expect(res.landmarks).toEqual(pose);
    expect(res.t_ms).toBe(67);
    delete window.__SG_POSE_FIXTURE__;
  });
});
