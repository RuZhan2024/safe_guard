import type { Point } from "../monitor/useMonitor";

interface Props {
  points: Point[];
  enter: number;
  exit: number;
  spanS?: number;
}

/** Fall probability over the last minute, with the alert thresholds. */
export function Timeline({ points, enter, exit, spanS = 60 }: Props) {
  const w = 600;
  const h = 120;
  const end = points.length ? points[points.length - 1]!.t : spanS;
  const start = end - spanS;
  const x = (t: number) => ((t - start) / spanS) * w;
  const y = (p: number) => h - p * h;
  const path = (key: "p" | "smoothed") =>
    points
      .map((pt, i) => `${i ? "L" : "M"}${x(pt.t).toFixed(1)},${y(pt[key]).toFixed(1)}`)
      .join("");
  const last = points[points.length - 1];
  return (
    <figure style={{ margin: 0 }}>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        width="100%"
        height="120"
        preserveAspectRatio="none"
        role="img"
        aria-label={
          last
            ? `Fall probability over the last minute; now ${Math.round(last.smoothed * 100)}%`
            : "Fall probability: no data yet"
        }
        style={{ background: "var(--surface-2)", borderRadius: 8 }}
      >
        <line
          x1="0"
          x2={w}
          y1={y(enter)}
          y2={y(enter)}
          stroke="var(--fall)"
          strokeDasharray="4 4"
        />
        <line x1="0" x2={w} y1={y(exit)} y2={y(exit)} stroke="var(--watch)" strokeDasharray="2 4" />
        <path d={path("p")} fill="none" stroke="var(--muted)" strokeWidth="1" opacity="0.6" />
        <path d={path("smoothed")} fill="none" stroke="var(--accent)" strokeWidth="2" />
      </svg>
      <figcaption style={{ fontSize: "0.85rem", color: "var(--muted)" }}>
        Fall probability, last {spanS} s (blue: smoothed; dashed: alert threshold{" "}
        {Math.round(enter * 100)}%)
      </figcaption>
    </figure>
  );
}
