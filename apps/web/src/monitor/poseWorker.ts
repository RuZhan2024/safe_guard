// Pose estimation in a Web Worker (task M5-02): frames arrive as ImageBitmaps, landmarks go
// back to the page, so the UI thread stays responsive.
import { FilesetResolver, PoseLandmarker } from "@mediapipe/tasks-vision";

import {
  type Delegate,
  LANDMARKER_OPTIONS,
  POSE_MODEL_URL,
  WASM_URL,
  toResult,
} from "./poseOptions";

type Request =
  | { type: "init"; origin: string }
  | { type: "frame"; t_ms: number; mp_ms: number; bitmap: ImageBitmap };

let landmarker: PoseLandmarker | null = null;

async function create(origin: string): Promise<Delegate> {
  // useModule: this is a module worker, where the classic loader (importScripts) is unavailable
  const fileset = await FilesetResolver.forVisionTasks(new URL(WASM_URL, origin).href, true);
  for (const delegate of ["GPU", "CPU"] as const) {
    try {
      landmarker = await PoseLandmarker.createFromOptions(fileset, {
        ...LANDMARKER_OPTIONS,
        baseOptions: { modelAssetPath: new URL(POSE_MODEL_URL, origin).href, delegate },
      });
      return delegate;
    } catch (e) {
      if (delegate === "CPU") throw e;
    }
  }
  throw new Error("unreachable");
}

self.onmessage = async (ev: MessageEvent<Request>) => {
  const msg = ev.data;
  if (msg.type === "init") {
    try {
      const delegate = await create(msg.origin);
      self.postMessage({ type: "ready", delegate });
    } catch (e) {
      self.postMessage({ type: "error", message: String(e) });
    }
    return;
  }
  if (!landmarker) {
    msg.bitmap.close();
    return;
  }
  const t0 = performance.now();
  try {
    const res = landmarker.detectForVideo(msg.bitmap, msg.mp_ms);
    self.postMessage({
      type: "pose",
      result: toResult(msg.t_ms, res.landmarks, performance.now() - t0),
    });
  } catch (e) {
    self.postMessage({ type: "error", message: String(e) });
  } finally {
    msg.bitmap.close();
  }
};
