import { CONNECTIONS } from "./skeleton";

export interface DrawOptions {
  color?: string;
  minVisibility?: number;
  lineWidth?: number;
}

/** Draw a skeleton (normalised coordinates) over a canvas of any size. */
export function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  landmarks: number[][] | null,
  visibility: number[] | null,
  { color = "#22c55e", minVisibility = 0.3, lineWidth = 3 }: DrawOptions = {},
): void {
  const { width, height } = ctx.canvas;
  ctx.clearRect(0, 0, width, height);
  if (!landmarks) return;
  const ok = (i: number) => (visibility?.[i] ?? 1) >= minVisibility;
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = "round";
  for (const [a, b] of CONNECTIONS) {
    const p = landmarks[a];
    const q = landmarks[b];
    if (!p || !q || !ok(a) || !ok(b)) continue;
    ctx.beginPath();
    ctx.moveTo(p[0]! * width, p[1]! * height);
    ctx.lineTo(q[0]! * width, q[1]! * height);
    ctx.stroke();
  }
  landmarks.forEach((p, i) => {
    if (!ok(i) || i < 11) return; // skip the face points
    ctx.beginPath();
    ctx.arc(p[0]! * width, p[1]! * height, lineWidth, 0, Math.PI * 2);
    ctx.fill();
  });
}
