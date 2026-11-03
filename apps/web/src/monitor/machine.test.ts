import { type MonitorAction, type MonitorPhase, isActive, monitorReducer } from "./machine";

const idle: MonitorPhase = { phase: "idle" };
const starting: MonitorPhase = { phase: "starting" };
const open: MonitorPhase = { phase: "running", connection: "open" };
const reconnecting: MonitorPhase = { phase: "running", connection: "reconnecting" };
const stopping: MonitorPhase = { phase: "stopping" };
const error: MonitorPhase = { phase: "error", message: "boom" };

const ALL: MonitorAction[] = [
  { type: "START" },
  { type: "READY" },
  { type: "CONNECTION_LOST" },
  { type: "CONNECTION_RESTORED" },
  { type: "SOURCE_ENDED" },
  { type: "STOP" },
  { type: "STOPPED" },
  { type: "FAIL", message: "boom" },
  { type: "RESET" },
];

// Every (state, action) pair: the expected next state; anything not listed is ignored.
const TABLE: Array<[MonitorPhase, MonitorAction["type"], MonitorPhase]> = [
  [idle, "START", starting],
  [starting, "READY", open],
  [starting, "STOP", stopping],
  [starting, "FAIL", error],
  [open, "CONNECTION_LOST", reconnecting],
  [reconnecting, "CONNECTION_RESTORED", open],
  [reconnecting, "CONNECTION_LOST", reconnecting],
  [open, "CONNECTION_RESTORED", open],
  [open, "STOP", stopping],
  [reconnecting, "STOP", stopping],
  [open, "SOURCE_ENDED", stopping],
  [reconnecting, "SOURCE_ENDED", stopping],
  [open, "FAIL", error],
  [reconnecting, "FAIL", error],
  [stopping, "STOPPED", idle],
  [stopping, "FAIL", error],
  [error, "RESET", idle],
  [error, "START", starting],
];

describe("monitorReducer", () => {
  for (const state of [idle, starting, open, reconnecting, stopping, error]) {
    for (const action of ALL) {
      const row = TABLE.find(([s, a]) => s === state && a === action.type);
      const expected = row ? row[2] : state;
      const label = `${JSON.stringify(state)} + ${action.type}`;
      it(`${label} -> ${row ? JSON.stringify(expected) : "unchanged"}`, () => {
        const next = monitorReducer(state, action);
        expect(next).toEqual(expected);
        if (!row) expect(next).toBe(state); // ignored actions keep the same object
      });
    }
  }

  it("keeps the failure message", () => {
    expect(monitorReducer(open, { type: "FAIL", message: "camera unplugged" })).toEqual({
      phase: "error",
      message: "camera unplugged",
    });
  });

  it("reports active phases", () => {
    expect([idle, starting, open, stopping, error].map(isActive)).toEqual([
      false,
      true,
      true,
      true,
      false,
    ]);
  });
});
