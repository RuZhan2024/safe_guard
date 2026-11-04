import { describe, expect, it } from "vitest";

import { describeAgreement } from "./agreement";

describe("describeAgreement", () => {
  it("has no value before the first scored window", () => {
    expect(describeAgreement(undefined)).toBe("–");
    expect(describeAgreement(Number.NaN)).toBe("–");
  });

  it("grades the members' spread", () => {
    expect(describeAgreement(0)).toBe("high (±0.00)");
    expect(describeAgreement(0.15)).toBe("medium (±0.15)");
    expect(describeAgreement(0.31)).toBe("low (±0.31)");
  });
});
