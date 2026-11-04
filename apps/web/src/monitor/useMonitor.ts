// Ties a frame source, the pose engine and the WebSocket stream together for the Monitor
// page: start() opens a session and streams poses, stop() closes it (which also lets the
// server finish any alert still waiting for confirmation).
import { type RefObject, useCallback, useEffect, useReducer, useRef, useState } from "react";

import { api, wsUrl } from "../api/client";
import { type DisplayState, initialDisplay, nextDisplay } from "./displayState";
import { drawSkeleton } from "./drawSkeleton";
import { initialPhase, isActive, monitorReducer } from "./machine";
import { type PoseEngine, getPoseEngine } from "./poseEngine";
import type { EventMessage, StatusMessage } from "./protocol";
import type { FrameSource } from "./sources";
import { StreamClient } from "./streamClient";

export interface Point {
  t: number; // seconds of stream time
  p: number;
  smoothed: number;
  spread: number;
}

export interface Stats {
  fps: number;
  inferenceMs: number;
  engine: string;
  backlog: number;
  dropped: number;
}

const HISTORY_S = 60;

/** How one monitoring run ended. */
export interface RunOutcome {
  /** Fall events of the run, including one raised when it closed. */
  eventIds: number[];
  error: string | null;
}

interface Run {
  source: FrameSource;
  client: StreamClient | null;
  sessionId: string | null;
  engine: PoseEngine | null;
  stopped: boolean;
  eventIds: number[];
  finish: (outcome: RunOutcome) => void;
}

export function useMonitor(
  videoRef: RefObject<HTMLVideoElement | null>,
  overlayRef: RefObject<HTMLCanvasElement | null>,
) {
  const [phase, dispatch] = useReducer(monitorReducer, initialPhase);
  const [display, setDisplay] = useState<DisplayState>(initialDisplay);
  const [history, setHistory] = useState<Point[]>([]);
  const [events, setEvents] = useState<EventMessage[]>([]);
  const [stats, setStats] = useState<Stats | null>(null);
  const [warning, setWarning] = useState<string | null>(null);

  const run = useRef<Run | null>(null);

  const teardown = useCallback(async (kind: "STOP" | "SOURCE_ENDED") => {
    const r = run.current;
    if (!r || r.stopped) return;
    r.stopped = true;
    dispatch({ type: kind });
    r.source.stop();
    r.client?.close();
    let eventIds = r.eventIds;
    try {
      if (r.sessionId) eventIds = (await api.closeSession(r.sessionId)).event_ids;
    } catch {
      // the session may already be gone (idle timeout); events are stored either way
    }
    run.current = null;
    dispatch({ type: "STOPPED" });
    r.finish({ eventIds, error: null });
  }, []);

  const start = useCallback(
    async (source: FrameSource): Promise<RunOutcome> => {
      const video = videoRef.current;
      if (!video || run.current) return { eventIds: [], error: "monitoring is already running" };
      dispatch({ type: "START" });
      setHistory([]);
      setEvents([]);
      setDisplay(initialDisplay);
      setWarning(null);
      let finish: (o: RunOutcome) => void = () => undefined;
      const outcome = new Promise<RunOutcome>((resolve) => {
        finish = resolve;
      });
      const r: Run = {
        source,
        client: null,
        sessionId: null,
        engine: null,
        stopped: false,
        eventIds: [],
        finish,
      };
      run.current = r;
      try {
        r.engine = await getPoseEngine();
        let busy = false;
        let frames = 0;
        let inference = 0;
        let windowStart = performance.now();
        const onFrame = (t_ms: number) => {
          if (busy || r.stopped || !r.client || !r.engine) return; // keep up: skip frames
          busy = true;
          r.engine
            .detect(video, t_ms)
            .then((pose) => {
              if (r.stopped) return;
              r.client?.send({ t_ms, landmarks: pose.landmarks, visibility: pose.visibility });
              const ctx = overlayRef.current?.getContext("2d");
              if (ctx) drawSkeleton(ctx, pose.landmarks, pose.visibility);
              frames += 1;
              inference += pose.inferenceMs;
              const now = performance.now();
              if (now - windowStart >= 1000) {
                setStats({
                  fps: (frames * 1000) / (now - windowStart),
                  inferenceMs: inference / frames,
                  engine: `${r.engine?.delegate ?? "?"} / ${r.engine?.where ?? "?"}`,
                  backlog: r.client?.backlog ?? 0,
                  dropped: r.client?.dropped ?? 0,
                });
                frames = 0;
                inference = 0;
                windowStart = now;
              }
            })
            .catch((e: unknown) => setWarning(`pose estimation failed on a frame: ${String(e)}`))
            .finally(() => {
              busy = false;
            });
        };
        const size = await source.open(video);
        if (overlayRef.current) {
          overlayRef.current.width = size.width;
          overlayRef.current.height = size.height;
        }
        const session = await api.createSession({ source: source.kind, ...size });
        r.sessionId = session.session_id;
        const client = new StreamClient(wsUrl(session.stream_path), {
          onMessage: (msg) => {
            if (msg.type === "status") onStatus(msg);
            else if (msg.type === "event") {
              if (msg.phase === "started") r.eventIds.push(msg.event_id);
              setEvents((ev) => [...ev, msg]);
            } else if (msg.type === "error") setWarning(`server: ${msg.detail}`);
          },
          onConnection: (c) =>
            dispatch({ type: c === "open" ? "CONNECTION_RESTORED" : "CONNECTION_LOST" }),
          onFatal: (reason) => {
            r.stopped = true;
            r.source.stop();
            run.current = null;
            const message = `Monitoring stopped: ${reason}.`;
            dispatch({ type: "FAIL", message });
            r.finish({ eventIds: r.eventIds, error: message });
          },
        });
        await client.connect();
        r.client = client;
        if (r.stopped) {
          client.close();
          return await outcome;
        }
        dispatch({ type: "READY" });
        // Play only now, so no frame of a replayed file is lost while connecting.
        await source.play(onFrame, () => void teardown("SOURCE_ENDED"));
      } catch (e) {
        r.stopped = true;
        r.source.stop();
        r.client?.close();
        if (r.sessionId) void api.closeSession(r.sessionId).catch(() => undefined);
        run.current = null;
        const message = describe(e);
        dispatch({ type: "FAIL", message });
        r.finish({ eventIds: r.eventIds, error: message });
      }
      return outcome;

      function onStatus(msg: StatusMessage) {
        setDisplay((d) => nextDisplay(d, msg.state));
        const point = {
          t: msg.t_ms / 1000,
          p: msg.p,
          smoothed: msg.smoothed,
          spread: msg.spread,
        };
        setHistory((h) => {
          const next = [...h, point];
          const cut = point.t - HISTORY_S;
          let i = 0;
          while (i < next.length && next[i]!.t < cut) i += 1;
          return i ? next.slice(i) : next;
        });
      }
    },
    [videoRef, overlayRef, teardown],
  );

  const stop = useCallback(() => void teardown("STOP"), [teardown]);
  const reset = useCallback(() => dispatch({ type: "RESET" }), []);

  // Leaving the page stops monitoring.
  useEffect(() => () => void teardown("STOP"), [teardown]);

  return {
    phase,
    active: isActive(phase),
    state: display.shown,
    history,
    events,
    stats,
    warning,
    start,
    stop,
    reset,
  };
}

function describe(e: unknown): string {
  if (e instanceof DOMException && e.name === "NotAllowedError") {
    return "Camera access was refused. Allow the camera in the browser and try again.";
  }
  if (e instanceof DOMException && e.name === "NotFoundError") return "No camera was found.";
  return e instanceof Error ? e.message : String(e);
}
