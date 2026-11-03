// Frame sources (task M5-03): a camera or a local video file, played in a <video> element.
// Each displayed frame is reported with its timestamp: media time for files (so the stream
// keeps the video's own timing at any playback speed), presentation time for cameras.

export type SourceKind = "live" | "replay";

export interface FrameSource {
  readonly kind: SourceKind;
  /** Attach to the video element; resolves with the frame size. */
  open(video: HTMLVideoElement): Promise<{ width: number; height: number }>;
  /** Start reporting frames (and, for files, start playback). */
  play(onFrame: (t_ms: number) => void, onEnded: () => void): Promise<void>;
  stop(): void;
}

type FrameCallback = (now: number, meta: { mediaTime: number; presentationTime?: number }) => void;

/** Calls `onFrame` for every new video frame until the returned function is called. */
function watchFrames(video: HTMLVideoElement, onFrame: FrameCallback): () => void {
  let stopped = false;
  if (typeof video.requestVideoFrameCallback === "function") {
    let id = 0;
    const tick = (now: number, meta: VideoFrameCallbackMetadata) => {
      if (stopped) return;
      onFrame(now, meta);
      id = video.requestVideoFrameCallback(tick);
    };
    id = video.requestVideoFrameCallback(tick);
    return () => {
      stopped = true;
      video.cancelVideoFrameCallback(id);
    };
  }
  // Fallback: poll on animation frames and report when the media time changes.
  let last = -1;
  let raf = 0;
  const poll = (now: number) => {
    if (stopped) return;
    if (video.currentTime !== last) {
      last = video.currentTime;
      onFrame(now, { mediaTime: video.currentTime });
    }
    raf = requestAnimationFrame(poll);
  };
  raf = requestAnimationFrame(poll);
  return () => {
    stopped = true;
    cancelAnimationFrame(raf);
  };
}

async function frameSize(video: HTMLVideoElement): Promise<{ width: number; height: number }> {
  if (!video.videoWidth) {
    await new Promise<void>((resolve) =>
      video.addEventListener("loadedmetadata", () => resolve(), { once: true }),
    );
  }
  return { width: video.videoWidth, height: video.videoHeight };
}

export class CameraSource implements FrameSource {
  readonly kind = "live" as const;
  private stream: MediaStream | null = null;
  private unwatch: (() => void) | null = null;
  private video: HTMLVideoElement | null = null;

  constructor(private readonly deviceId?: string) {}

  async open(video: HTMLVideoElement) {
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: {
        deviceId: this.deviceId ? { exact: this.deviceId } : undefined,
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
      audio: false,
    });
    this.video = video;
    video.srcObject = this.stream;
    video.muted = true;
    await video.play();
    return frameSize(video);
  }

  async play(onFrame: (t_ms: number) => void, onEnded: () => void) {
    const video = this.video;
    if (!video || !this.stream) throw new Error("camera is not open");
    const t0 = performance.now();
    let last = -1;
    this.unwatch = watchFrames(video, (now, meta) => {
      const t = Math.round((meta.presentationTime ?? now) - t0);
      if (t > last) {
        last = t;
        onFrame(t);
      }
    });
    this.stream.getVideoTracks()[0]?.addEventListener("ended", onEnded, { once: true });
    return Promise.resolve();
  }

  stop(): void {
    this.unwatch?.();
    this.stream?.getTracks().forEach((t) => t.stop());
    if (this.video) this.video.srcObject = null;
    this.stream = null;
  }
}

export class FileSource implements FrameSource {
  readonly kind = "replay" as const;
  private url: string | null = null;
  private unwatch: (() => void) | null = null;
  private video: HTMLVideoElement | null = null;

  constructor(
    private readonly file: File | string,
    private readonly playbackRate = 1,
  ) {}

  async open(video: HTMLVideoElement) {
    this.video = video;
    this.url = typeof this.file === "string" ? this.file : URL.createObjectURL(this.file);
    video.srcObject = null;
    video.src = this.url;
    video.muted = true;
    video.playsInline = true;
    return frameSize(video);
  }

  async play(onFrame: (t_ms: number) => void, onEnded: () => void) {
    const video = this.video;
    if (!video) throw new Error("video is not open");
    let last = -1;
    this.unwatch = watchFrames(video, (_now, meta) => {
      const t = Math.round(meta.mediaTime * 1000);
      if (t > last) {
        last = t;
        onFrame(t);
      }
    });
    video.addEventListener("ended", onEnded, { once: true });
    video.playbackRate = this.playbackRate;
    await video.play();
  }

  stop(): void {
    this.unwatch?.();
    if (this.video) {
      this.video.pause();
      this.video.removeAttribute("src");
      this.video.load();
    }
    if (this.url && typeof this.file !== "string") URL.revokeObjectURL(this.url);
    this.url = null;
  }
}

export async function listCameras(): Promise<MediaDeviceInfo[]> {
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices.filter((d) => d.kind === "videoinput");
}
