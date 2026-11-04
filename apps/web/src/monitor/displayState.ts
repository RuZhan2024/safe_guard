// Steadier status badge (borrowed from v2's frontend triage smoothing). The server already
// decides alerts (smoothing, k-of-n, confirmation); this only stops the *display* from
// flickering between "normal" and "watching" on single borderline windows. A fall is
// shown at once: delaying it would delay the alarm.
import type { MonitorState } from "./protocol";

/** Consecutive status messages needed before the badge switches to a state. */
export const CONFIRM_COUNT: Readonly<Record<MonitorState, number>> = {
  fall: 1,
  watch: 2,
  normal: 2,
};

export interface DisplayState {
  shown: MonitorState | null;
  candidate: MonitorState | null;
  count: number;
}

export const initialDisplay: DisplayState = { shown: null, candidate: null, count: 0 };

export function nextDisplay(prev: DisplayState, incoming: MonitorState): DisplayState {
  if (prev.shown === null) return { shown: incoming, candidate: incoming, count: 1 };
  const count = prev.candidate === incoming ? prev.count + 1 : 1;
  const shown = incoming === prev.shown || count >= CONFIRM_COUNT[incoming] ? incoming : prev.shown;
  return { shown, candidate: incoming, count };
}
