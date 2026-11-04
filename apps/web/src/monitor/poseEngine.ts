// Runs MediaPipe Pose Landmarker: in a Web Worker when possible, otherwise on the page.
import { FilesetResolver, PoseLandmarker } from "@mediapipe/tasks-vision";

import { FixtureEngine } from "./fixtureEngine";
import {
  type Delegate,
  LANDMARKER_OPTIONS,
  POSE_MODEL_URL,
  type PoseResult,
  WASM_URL,
  toResult,
} from "./poseOptions";

export interface PoseEngine {
  readonly delegate: Delegate;
  readonly where: "worker" | "page" | "fixture";
  /** Detect the pose in the current video frame. Timestamps must increase. */
  detect(video: HTMLVideoElement, t_ms: number): Promise<PoseResult>;
  close(): void;
}

/** MediaPipe needs strictly increasing timestamps for the whole life of a landmarker, but
 * stream time restarts with every session (a replayed file starts at 0). */
class MediaPipeClock {
  private last = 0;
  next(t_ms: number): number {
    this.last = Math.max(Math.round(t_ms), this.last + 1);
    return this.last;
  }
}

type WorkerReply =
  | { type: "ready"; delegate: Delegate }
  | { type: "pose"; result: PoseResult }
  | { type: "error"; message: string };

class WorkerEngine implements PoseEngine {
  readonly where = "worker" as const;
  private waiting: ((r: PoseResult) => void) | null = null;
  private failing: ((e: Error) => void) | null = null;
  private readonly clock = new MediaPipeClock();

  constructor(
    private readonly worker: Worker,
    readonly delegate: Delegate,
  ) {
    worker.onmessage = (ev: MessageEvent<WorkerReply>) => {
      const msg = ev.data;
      if (msg.type === "pose") this.waiting?.(msg.result);
      else if (msg.type === "error") this.failing?.(new Error(msg.message));
      this.waiting = null;
      this.failing = null;
    };
  }

  static async start(): Promise<WorkerEngine> {
    const worker = new Worker(new URL("./poseWorker.ts", import.meta.url), { type: "module" });
    const delegate = await new Promise<Delegate>((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error("pose worker did not start")), 60_000);
      worker.onmessage = (ev: MessageEvent<WorkerReply>) => {
        clearTimeout(timeout);
        if (ev.data.type === "ready") resolve(ev.data.delegate);
        else reject(new Error(ev.data.type === "error" ? ev.data.message : "unexpected reply"));
      };
      worker.onerror = (e) => {
        clearTimeout(timeout);
        reject(new Error(e.message || "pose worker failed"));
      };
      worker.postMessage({ type: "init", origin: window.location.origin });
    });
    return new WorkerEngine(worker, delegate);
  }

  async detect(video: HTMLVideoElement, t_ms: number): Promise<PoseResult> {
    const bitmap = await createImageBitmap(video);
    return new Promise((resolve, reject) => {
      this.waiting = resolve;
      this.failing = reject;
      const mp_ms = this.clock.next(t_ms);
      this.worker.postMessage({ type: "frame", t_ms, mp_ms, bitmap }, [bitmap]);
    });
  }

  close(): void {
    this.worker.terminate();
  }
}

class PageEngine implements PoseEngine {
  readonly where = "page" as const;
  private readonly clock = new MediaPipeClock();
  constructor(
    private readonly landmarker: PoseLandmarker,
    readonly delegate: Delegate,
  ) {}

  static async start(): Promise<PageEngine> {
    const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
    for (const delegate of ["GPU", "CPU"] as const) {
      try {
        const lm = await PoseLandmarker.createFromOptions(fileset, {
          ...LANDMARKER_OPTIONS,
          baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate },
        });
        return new PageEngine(lm, delegate);
      } catch (e) {
        if (delegate === "CPU") throw e;
      }
    }
    throw new Error("unreachable");
  }

  detect(video: HTMLVideoElement, t_ms: number): Promise<PoseResult> {
    const t0 = performance.now();
    const res = this.landmarker.detectForVideo(video, this.clock.next(t_ms));
    return Promise.resolve(toResult(t_ms, res.landmarks, performance.now() - t0));
  }

  close(): void {
    this.landmarker.close();
  }
}

let shared: Promise<PoseEngine> | null = null;

/** The pose engine, created once per page (loading the model takes a few seconds). An
 * end-to-end test can supply recorded poses instead (see fixtureEngine.ts). */
export function getPoseEngine(): Promise<PoseEngine> {
  if (window.__SG_POSE_FIXTURE__) return Promise.resolve(new FixtureEngine());
  shared ??= WorkerEngine.start().catch((e: unknown) => {
    console.warn("pose worker unavailable, running on the page instead:", e);
    return PageEngine.start();
  });
  shared.catch(() => {
    shared = null; // allow a retry after a failure
  });
  return shared;
}
