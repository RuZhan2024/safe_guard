import { useEffect, useRef, useState } from "react";

import type { Skeleton } from "../api/types";
import { drawSkeleton } from "../monitor/drawSkeleton";
import ui from "./ui.module.css";

/** Plays back the skeleton frames stored with an event (never video). */
export function SkeletonPlayer({ clip }: { clip: Skeleton }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const frames = clip.frames;
  const frame = frames[Math.min(index, frames.length - 1)];
  const t0 = frames[0]?.t_ms ?? 0;
  const alertMs = clip.stream_start_s * 1000;

  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx || !frame) return;
    const isAfter = frame.t_ms >= alertMs;
    drawSkeleton(ctx, frame.landmarks ?? null, frame.visibility ?? null, {
      color: isAfter ? "#f85149" : "#3fb950",
    });
  }, [frame, alertMs]);

  useEffect(() => {
    if (!playing) return;
    const cur = frames[index];
    const next = frames[index + 1];
    if (!cur || !next) {
      setPlaying(false);
      return;
    }
    const id = setTimeout(() => setIndex(index + 1), Math.min(next.t_ms - cur.t_ms, 500));
    return () => clearTimeout(id);
  }, [playing, index, frames]);

  if (!frames.length) return <p className={ui.muted}>No skeleton frames were stored.</p>;
  const seconds = ((frame?.t_ms ?? t0) - alertMs) / 1000;
  return (
    <div className={ui.stack}>
      <canvas
        ref={canvas}
        width={640}
        height={480}
        style={{ width: "100%", maxWidth: 640, background: "#0d1117", borderRadius: 8 }}
        role="img"
        aria-label={`Skeleton at ${seconds.toFixed(1)} s from the alert`}
      />
      <div className={ui.row}>
        <button
          type="button"
          className={ui.button}
          onClick={() => {
            if (index >= frames.length - 1) setIndex(0);
            setPlaying(!playing);
          }}
        >
          {playing ? "Pause" : "Play"}
        </button>
        <input
          type="range"
          min={0}
          max={frames.length - 1}
          value={index}
          onChange={(e) => {
            setPlaying(false);
            setIndex(Number(e.target.value));
          }}
          aria-label="Position in clip"
          style={{ flex: 1 }}
        />
        <span className={ui.muted} style={{ minWidth: "7rem", textAlign: "right" }}>
          {seconds >= 0 ? "+" : ""}
          {seconds.toFixed(1)} s from alert
        </span>
      </div>
      <p className={ui.muted} style={{ margin: 0 }}>
        Green: before the alert; red: after.{" "}
        {clip.complete ? "" : "The clip is incomplete (monitoring stopped early)."}
      </p>
    </div>
  );
}
