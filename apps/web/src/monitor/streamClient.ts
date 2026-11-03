// WebSocket client for one monitoring session (task M5-04).
//
// Frames are batched (every `batchMs`) and kept while the connection is down, so a short
// network drop loses nothing: after reconnecting, the backlog is sent first. The backlog
// is limited to the newest `backlogMs` of frames; older ones are dropped and counted.
import { FATAL_CLOSE, type PoseFrame, type ServerMessage } from "./protocol";

export interface SocketLike {
  readyState: number;
  onopen: ((ev: Event) => void) | null;
  onclose: ((ev: CloseEvent) => void) | null;
  onmessage: ((ev: MessageEvent) => void) | null;
  onerror: ((ev: Event) => void) | null;
  send(data: string): void;
  close(code?: number, reason?: string): void;
}

export type SocketFactory = (url: string) => SocketLike;

export interface StreamClientOptions {
  onMessage: (msg: ServerMessage) => void;
  onConnection?: (state: "open" | "reconnecting") => void;
  /** The session cannot continue (not logged in, session gone, replaced by another tab). */
  onFatal?: (reason: string) => void;
  socketFactory?: SocketFactory;
  batchMs?: number;
  maxBatch?: number;
  backlogMs?: number;
  reconnectDelaysMs?: number[];
  /** Give up after this many failed reconnect attempts in a row. */
  maxReconnects?: number;
}

const OPEN = 1;

export class StreamClient {
  private socket: SocketLike | null = null;
  private pending: PoseFrame[] = [];
  private timer: ReturnType<typeof setInterval> | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private attempts = 0;
  private closed = false;
  private helloSeen = false;
  dropped = 0;

  private readonly opts: Required<Omit<StreamClientOptions, "onConnection" | "onFatal">> &
    Pick<StreamClientOptions, "onConnection" | "onFatal">;

  constructor(
    private readonly url: string,
    options: StreamClientOptions,
  ) {
    this.opts = {
      socketFactory: (u) => new WebSocket(u),
      batchMs: 200,
      maxBatch: 60,
      backlogMs: 10_000,
      reconnectDelaysMs: [500, 1000, 2000, 4000, 8000],
      maxReconnects: 30,
      ...options,
    };
  }

  /** Open the connection; resolves when the server says hello. */
  connect(): Promise<void> {
    return new Promise((resolve, reject) => {
      this.open(resolve, reject);
      this.timer = setInterval(() => this.flush(), this.opts.batchMs);
    });
  }

  private open(onHello?: () => void, onFail?: (e: Error) => void): void {
    const ws = this.opts.socketFactory(this.url);
    this.socket = ws;
    this.helloSeen = false;
    ws.onmessage = (ev: MessageEvent) => {
      let msg: ServerMessage;
      try {
        msg = JSON.parse(String(ev.data)) as ServerMessage;
      } catch {
        return;
      }
      if (msg.type === "hello" && !this.helloSeen) {
        this.helloSeen = true;
        const reconnected = this.attempts > 0;
        this.attempts = 0;
        if (reconnected) this.opts.onConnection?.("open");
        onHello?.();
        onHello = undefined;
        onFail = undefined;
        this.flush();
      }
      this.opts.onMessage(msg);
    };
    ws.onclose = (ev: CloseEvent) => {
      if (this.socket !== ws) return;
      this.socket = null;
      if (this.closed) return;
      const fatal = FATAL_CLOSE[ev.code];
      if (fatal) {
        this.stop();
        onFail?.(new Error(fatal));
        this.opts.onFatal?.(fatal);
        return;
      }
      if (onFail) {
        // never connected: report instead of retrying
        this.stop();
        onFail(new Error("could not connect to the server"));
        return;
      }
      this.scheduleReconnect();
    };
    ws.onerror = () => {
      // a close event follows; handled there
    };
  }

  private scheduleReconnect(): void {
    if (this.attempts >= this.opts.maxReconnects) {
      this.stop();
      this.opts.onFatal?.("lost the connection to the server");
      return;
    }
    if (this.attempts === 0) this.opts.onConnection?.("reconnecting");
    const delays = this.opts.reconnectDelaysMs;
    const delay = delays[Math.min(this.attempts, delays.length - 1)] ?? 1000;
    this.attempts += 1;
    this.reconnectTimer = setTimeout(() => this.open(), delay);
  }

  /** Queue one frame (sent with the next batch). */
  send(frame: PoseFrame): void {
    if (this.closed) return;
    this.pending.push(frame);
    const newest = frame.t_ms;
    let drop = 0;
    while (drop < this.pending.length && newest - this.pending[drop]!.t_ms > this.opts.backlogMs) {
      drop += 1;
    }
    if (drop) {
      this.pending.splice(0, drop);
      this.dropped += drop;
    }
  }

  flush(): void {
    const ws = this.socket;
    if (!ws || ws.readyState !== OPEN || !this.helloSeen) return;
    while (this.pending.length) {
      const batch = this.pending.splice(0, this.opts.maxBatch);
      ws.send(JSON.stringify({ type: "frames", v: 1, frames: batch }));
    }
  }

  get backlog(): number {
    return this.pending.length;
  }

  /** Send what is left and close. */
  close(): void {
    if (this.closed) return;
    this.flush();
    this.stop();
    this.socket?.close(1000, "monitoring stopped");
    this.socket = null;
  }

  private stop(): void {
    this.closed = true;
    if (this.timer) clearInterval(this.timer);
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer);
    this.timer = null;
    this.reconnectTimer = null;
  }
}
