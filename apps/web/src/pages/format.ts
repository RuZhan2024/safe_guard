export const formatTime = (iso: string): string =>
  new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "medium" });

export const REVIEW_LABEL: Record<string, string> = {
  unreviewed: "Not reviewed",
  confirmed: "Confirmed fall",
  false_alarm: "False alarm",
};

export const pct = (p: number): string => `${Math.round(p * 100)}%`;

export function startOfToday(): string {
  const d = new Date();
  d.setHours(0, 0, 0, 0);
  return d.toISOString();
}
