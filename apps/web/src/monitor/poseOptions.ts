// Pose Landmarker settings shared by the worker and the main-thread fallback. They must
// match configs/pose.yaml (heavy model, all thresholds 0.5; ADR 0009).
export const POSE_MODEL_URL = "/models/pose_landmarker.task";
export const WASM_URL = "/mediapipe/wasm";

export const LANDMARKER_OPTIONS = {
  runningMode: "VIDEO",
  numPoses: 1,
  minPoseDetectionConfidence: 0.5,
  minPosePresenceConfidence: 0.5,
  minTrackingConfidence: 0.5,
  outputSegmentationMasks: false,
} as const;

export type Delegate = "GPU" | "CPU";

export interface PoseResult {
  t_ms: number;
  landmarks: number[][] | null;
  visibility: number[] | null;
  inferenceMs: number;
}

interface Landmark {
  x: number;
  y: number;
  z: number;
  visibility?: number;
}

export function toResult(t_ms: number, people: Landmark[][], inferenceMs: number): PoseResult {
  const person = people[0];
  if (!person || person.length === 0)
    return { t_ms, landmarks: null, visibility: null, inferenceMs };
  return {
    t_ms,
    landmarks: person.map((p) => [p.x, p.y, p.z]),
    visibility: person.map((p) => p.visibility ?? 0),
    inferenceMs,
  };
}
