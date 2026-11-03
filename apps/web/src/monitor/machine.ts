// Monitor lifecycle: idle -> starting -> running -> stopping -> idle (task M5-04).
// A pure reducer, so every transition is unit-tested and the UI cannot reach a state the
// design does not allow (for example starting twice, or stopping while idle).

export type Connection = "open" | "reconnecting";

export type MonitorPhase =
  | { phase: "idle" }
  | { phase: "starting" }
  | { phase: "running"; connection: Connection }
  | { phase: "stopping" }
  | { phase: "error"; message: string };

export type MonitorAction =
  | { type: "START" }
  | { type: "READY" }
  | { type: "CONNECTION_LOST" }
  | { type: "CONNECTION_RESTORED" }
  | { type: "SOURCE_ENDED" }
  | { type: "STOP" }
  | { type: "STOPPED" }
  | { type: "FAIL"; message: string }
  | { type: "RESET" };

export const initialPhase: MonitorPhase = { phase: "idle" };

export function monitorReducer(state: MonitorPhase, action: MonitorAction): MonitorPhase {
  switch (state.phase) {
    case "idle":
      return action.type === "START" ? { phase: "starting" } : state;
    case "starting":
      switch (action.type) {
        case "READY":
          return { phase: "running", connection: "open" };
        case "STOP":
          return { phase: "stopping" };
        case "FAIL":
          return { phase: "error", message: action.message };
        default:
          return state;
      }
    case "running":
      switch (action.type) {
        case "CONNECTION_LOST":
          return { phase: "running", connection: "reconnecting" };
        case "CONNECTION_RESTORED":
          return { phase: "running", connection: "open" };
        case "STOP":
        case "SOURCE_ENDED":
          return { phase: "stopping" };
        case "FAIL":
          return { phase: "error", message: action.message };
        default:
          return state;
      }
    case "stopping":
      switch (action.type) {
        case "STOPPED":
          return { phase: "idle" };
        case "FAIL":
          return { phase: "error", message: action.message };
        default:
          return state;
      }
    case "error":
      switch (action.type) {
        case "RESET":
          return { phase: "idle" };
        case "START":
          return { phase: "starting" };
        default:
          return state;
      }
  }
}

export const isActive = (s: MonitorPhase): boolean =>
  s.phase === "starting" || s.phase === "running" || s.phase === "stopping";
