import { useEffect, useRef, useState } from "react";
import { Link } from "react-router";

import { useModel, useReplayClips } from "../api/queries";
import type { ReplayClip } from "../api/types";
import { StatusBadge } from "../components/StatusBadge";
import { Timeline } from "../components/Timeline";
import ui from "../components/ui.module.css";
import { describeAgreement } from "../monitor/agreement";
import { CameraSource, FileSource, listCameras } from "../monitor/sources";
import { useMonitor } from "../monitor/useMonitor";
import styles from "./MonitorPage.module.css";
import { type ClipResult, ReplayResults } from "./ReplayResults";

/** Lowest pose frame rate the model was checked at (sg-ml fps-check). */
const MIN_TESTED_FPS = 5;

type Tab = "live" | "replay";

const GROUP = { fall: "Falls", adl: "Everyday activities", unknown: "Other" } as const;

export function MonitorPage() {
  const [tab, setTab] = useState<Tab>("live");
  const video = useRef<HTMLVideoElement>(null);
  const overlay = useRef<HTMLCanvasElement>(null);
  const m = useMonitor(video, overlay);
  const model = useModel();
  const [cameras, setCameras] = useState<MediaDeviceInfo[]>([]);
  const [cameraId, setCameraId] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [rate, setRate] = useState(1);
  const clips = useReplayClips();
  const [replayFrom, setReplayFrom] = useState<"recorded" | "file">("recorded");
  const [clipId, setClipId] = useState("");
  const [results, setResults] = useState<ClipResult[]>([]);
  const [batch, setBatch] = useState<{ done: number; total: number } | null>(null);
  const cancelBatch = useRef(false);
  const recorded = clips.data ?? [];
  const clip = recorded.find((c) => c.id === clipId) ?? recorded[0];

  useEffect(() => {
    listCameras()
      .then(setCameras)
      .catch(() => setCameras([]));
  }, [m.phase.phase]);

  const running = m.phase.phase === "running";
  const reconnecting = m.phase.phase === "running" && m.phase.connection === "reconnecting";
  const badge =
    m.phase.phase === "starting" || reconnecting
      ? "connecting"
      : running && m.state
        ? m.state
        : "off";

  const runClip = async (c: ReplayClip): Promise<boolean> => {
    const outcome = await m.start(new FileSource(c.url, rate));
    if (outcome.error) return false;
    setResults((r) => [
      ...r.filter((x) => x.clip.id !== c.id),
      { clip: c, eventIds: outcome.eventIds },
    ]);
    return true;
  };

  const start = () => {
    if (tab === "live") void m.start(new CameraSource(cameraId || undefined));
    else if (replayFrom === "file" && file) void m.start(new FileSource(file, rate));
    else if (replayFrom === "recorded" && clip) void runClip(clip);
  };

  const runAll = async () => {
    cancelBatch.current = false;
    setResults([]);
    for (let i = 0; i < recorded.length; i += 1) {
      if (cancelBatch.current) break;
      setBatch({ done: i, total: recorded.length });
      setClipId(recorded[i]!.id);
      if (!(await runClip(recorded[i]!))) break;
    }
    setBatch(null);
  };

  const stop = () => {
    cancelBatch.current = true;
    m.stop();
  };

  return (
    <div className={ui.stack}>
      <div className={ui.row} style={{ justifyContent: "space-between" }}>
        <h1 style={{ margin: 0 }}>Monitor</h1>
        <StatusBadge state={badge} />
      </div>

      {model.data?.accepted_failed_gates && (
        <p className={ui.notice}>
          This model ({model.data.version}) did not meet every acceptance target:{" "}
          {model.data.accepted_failed_gates}
        </p>
      )}

      <div className={ui.tabs} role="tablist" aria-label="Source">
        {(["live", "replay"] as const).map((t) => (
          <button
            key={t}
            type="button"
            role="tab"
            aria-selected={tab === t}
            className={ui.tab}
            disabled={m.active}
            onClick={() => setTab(t)}
          >
            {t === "live" ? "Live camera" : "Replay a video"}
          </button>
        ))}
      </div>

      <div className={ui.row}>
        {tab === "live" ? (
          <label className={ui.label}>
            Camera
            <select
              className={ui.select}
              value={cameraId}
              onChange={(e) => setCameraId(e.target.value)}
              disabled={m.active}
            >
              <option value="">Default camera</option>
              {cameras.map((c, i) => (
                <option key={c.deviceId || i} value={c.deviceId}>
                  {c.label || `Camera ${i + 1}`}
                </option>
              ))}
            </select>
          </label>
        ) : (
          <>
            <label className={ui.label}>
              Video
              <select
                className={ui.select}
                value={replayFrom}
                onChange={(e) => setReplayFrom(e.target.value as "recorded" | "file")}
                disabled={m.active}
              >
                <option value="recorded">Recorded test clips</option>
                <option value="file">A file on this computer</option>
              </select>
            </label>
            {replayFrom === "recorded" ? (
              <label className={ui.label}>
                Clip
                <select
                  className={ui.select}
                  value={clip?.id ?? ""}
                  onChange={(e) => setClipId(e.target.value)}
                  disabled={m.active || !recorded.length}
                >
                  {!recorded.length && <option value="">No recorded clips on the server</option>}
                  {(["fall", "adl", "unknown"] as const).map((label) => {
                    const group = recorded.filter((c) => c.label === label);
                    return group.length ? (
                      <optgroup key={label} label={GROUP[label]}>
                        {group.map((c) => (
                          <option key={c.id} value={c.id}>
                            {c.name}
                          </option>
                        ))}
                      </optgroup>
                    ) : null;
                  })}
                </select>
              </label>
            ) : (
              <label className={ui.label}>
                Video file (stays on this computer)
                <input
                  className={ui.input}
                  type="file"
                  accept="video/*"
                  disabled={m.active}
                  onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                />
              </label>
            )}
            <label className={ui.label}>
              Speed
              <select
                className={ui.select}
                value={rate}
                onChange={(e) => setRate(Number(e.target.value))}
                disabled={m.active}
              >
                <option value={1}>1×</option>
                <option value={0.5}>0.5× (slower computers)</option>
                <option value={0.25}>0.25×</option>
              </select>
            </label>
          </>
        )}
        <div style={{ alignSelf: "flex-end" }} className={ui.row}>
          {!m.active ? (
            <>
              <button
                type="button"
                className={`${ui.button} ${ui.primary}`}
                onClick={start}
                disabled={tab === "replay" && (replayFrom === "file" ? !file : !clip)}
              >
                Start monitoring
              </button>
              {tab === "replay" && replayFrom === "recorded" && recorded.length > 1 && (
                <button type="button" className={ui.button} onClick={() => void runAll()}>
                  Run all {recorded.length} clips
                </button>
              )}
            </>
          ) : (
            <button
              type="button"
              className={ui.button}
              onClick={stop}
              disabled={m.phase.phase === "stopping"}
            >
              {m.phase.phase === "stopping" ? "Stopping…" : batch ? "Stop all" : "Stop"}
            </button>
          )}
        </div>
      </div>

      {m.phase.phase === "starting" && (
        <p className={ui.muted}>
          Loading the pose model and connecting… (the first start takes a few seconds)
        </p>
      )}
      {m.phase.phase === "error" && (
        <p className={ui.error} role="alert">
          {m.phase.message}{" "}
          <button type="button" className={ui.button} onClick={m.reset}>
            Dismiss
          </button>
        </p>
      )}
      {reconnecting && (
        <p className={ui.notice} role="status">
          Connection lost; reconnecting. Poses are kept for up to 10 seconds.
        </p>
      )}
      {m.warning && <p className={ui.muted}>{m.warning}</p>}
      {tab === "replay" && replayFrom === "recorded" && clip && (
        <p className={ui.muted} style={{ margin: 0 }}>
          {batch ? `Clip ${batch.done + 1} of ${batch.total}: ` : ""}
          <strong>{clip.name}</strong>, expected:{" "}
          {clip.label === "fall"
            ? "a fall"
            : clip.label === "adl"
              ? "no fall (everyday activity)"
              : "unknown"}
        </p>
      )}

      <div className={styles.layout}>
        <div className={styles.stage}>
          <video
            ref={video}
            className={styles.video}
            playsInline
            muted
            aria-label="Monitored video"
          />
          <canvas ref={overlay} className={styles.overlay} aria-hidden="true" />
          {!m.active && <div className={styles.placeholder}>Not monitoring</div>}
        </div>
        <aside className={ui.stack}>
          <section className={ui.card} aria-labelledby="m-events">
            <h2 id="m-events">Falls this session</h2>
            {m.events.filter((e) => e.phase === "started").length === 0 ? (
              <p className={ui.muted}>None.</p>
            ) : (
              <ul>
                {m.events
                  .filter((e) => e.phase === "started")
                  .map((e) => (
                    <li key={e.event_id}>
                      <Link to={`/events/${e.event_id}`}>Event #{e.event_id}</Link> at{" "}
                      {e.stream_t_s.toFixed(1)} s
                    </li>
                  ))}
              </ul>
            )}
          </section>
          <section className={ui.card} aria-labelledby="m-stats">
            <h2 id="m-stats">Pose estimation</h2>
            <dl className={ui.kv}>
              <dt>Frames/s</dt>
              <dd>{m.stats ? m.stats.fps.toFixed(1) : "–"}</dd>
              <dt>Per frame</dt>
              <dd>{m.stats ? `${m.stats.inferenceMs.toFixed(0)} ms` : "–"}</dd>
              <dt>Runs on</dt>
              <dd>{m.stats?.engine ?? "–"}</dd>
              <dt>Model</dt>
              <dd>{model.data ? `${model.data.version} (${model.data.preset})` : "–"}</dd>
              {model.data?.ensemble && (
                <>
                  <dt>Model agreement</dt>
                  <dd title="How much the ensemble's members agree on the latest window">
                    {describeAgreement(m.history.at(-1)?.spread)}
                  </dd>
                </>
              )}
            </dl>
            {/* Validated down to 5 frames/s (docs/experiments.md, frame-rate check). */}
            {m.stats && m.stats.fps < MIN_TESTED_FPS && (
              <p className={ui.notice}>
                Pose estimation is slow on this device ({m.stats.fps.toFixed(1)} frames/s); the
                model was only tested down to {MIN_TESTED_FPS} frames/s. For replays, choose a
                slower speed.
              </p>
            )}
          </section>
        </aside>
      </div>
      {results.length > 0 && <ReplayResults results={results} running={batch !== null} />}
      {model.data && (
        <section className={ui.card}>
          <Timeline
            points={m.history}
            enter={model.data.policy.enter_threshold}
            exit={model.data.policy.exit_threshold}
          />
        </section>
      )}
    </div>
  );
}
