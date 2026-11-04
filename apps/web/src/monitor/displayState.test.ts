import { type DisplayState, initialDisplay, nextDisplay } from "./displayState";
import type { MonitorState } from "./protocol";

const run = (states: MonitorState[]): Array<MonitorState | null> => {
  let d: DisplayState = initialDisplay;
  return states.map((s) => (d = nextDisplay(d, s)).shown);
};

describe("nextDisplay", () => {
  it("shows the first state at once", () => {
    expect(run(["normal"])).toEqual(["normal"]);
  });

  it("ignores a single borderline window", () => {
    expect(run(["normal", "watch", "normal", "normal"])).toEqual([
      "normal",
      "normal",
      "normal",
      "normal",
    ]);
  });

  it("switches after two consecutive windows", () => {
    expect(run(["normal", "watch", "watch", "normal", "normal"])).toEqual([
      "normal",
      "normal",
      "watch",
      "watch",
      "normal",
    ]);
  });

  it("shows a fall immediately", () => {
    expect(run(["normal", "fall"])).toEqual(["normal", "fall"]);
  });

  it("leaves a fall only after two calm windows", () => {
    expect(run(["fall", "watch", "fall", "normal", "normal"])).toEqual([
      "fall",
      "fall",
      "fall",
      "fall",
      "normal",
    ]);
  });
});
