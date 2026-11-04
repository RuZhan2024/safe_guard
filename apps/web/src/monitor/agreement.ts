// The ensemble's members each give a fall probability; their spread (standard deviation)
// says how sure the model is. Shown on the Monitor page; the server may also use it to hold
// back an alert (preset max_spread).

/** Spread below which the members count as agreeing, and above which as disagreeing. */
export const AGREE_BELOW = 0.1;
export const DISAGREE_ABOVE = 0.2;

export function describeAgreement(spread: number | undefined): string {
  if (spread === undefined || !Number.isFinite(spread)) return "–";
  const level = spread < AGREE_BELOW ? "high" : spread <= DISAGREE_ABOVE ? "medium" : "low";
  return `${level} (±${spread.toFixed(2)})`;
}
