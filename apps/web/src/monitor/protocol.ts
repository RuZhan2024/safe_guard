// WebSocket protocol v1 (apps/api/src/safe_guard_api/routes/sessions.py).

export type MonitorState = "normal" | "watch" | "fall";

/** One pose frame: 33 [x, y, z] in normalised image coordinates, or null (no person). */
export interface PoseFrame {
  t_ms: number;
  landmarks: number[][] | null;
  visibility: number[] | null;
}

export interface HelloMessage {
  type: "hello";
  session_id: string;
  model_version: string;
  preset: string;
  window_s: number;
  stride_s: number;
}

export interface StatusMessage {
  type: "status";
  t_ms: number;
  p: number;
  smoothed: number;
  state: MonitorState;
  /** How much an ensemble's members disagree (std of their probabilities; 0 for one model). */
  spread: number;
  event_id: number | null;
  dropped: number;
}

export interface EventMessage {
  type: "event";
  event_id: number;
  phase: "started" | "ended";
  stream_t_s: number;
}

export interface ErrorMessage {
  type: "error";
  code: string;
  detail: string;
}

export type ServerMessage =
  HelloMessage | StatusMessage | EventMessage | ErrorMessage | { type: "pong" };

/** Close codes after which reconnecting cannot help. */
export const FATAL_CLOSE: Readonly<Record<number, string>> = {
  4401: "not logged in",
  4404: "the monitoring session no longer exists",
  4409: "monitoring was opened in another tab",
};
