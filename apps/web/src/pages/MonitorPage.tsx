import { useEffect, useRef, useState } from "react";
import { Link } from "react-router";

import { useModel } from "../api/queries";
import { StatusBadge } from "../components/StatusBadge";
import { Timeline } from "../components/Timeline";
import ui from "../components/ui.module.css";
import { CameraSource, FileSource, listCameras } from "../monitor/sources";
import { useMonitor } from "../monitor/useMonitor";
import styles from "./MonitorPage.module.css";

type Tab = "live" | "replay";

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

  const start = () => {
    if (tab === "live") void m.start(new CameraSource(cameraId || undefined));
    else if (file) void m.start(new FileSource(file, rate));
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
              Video file (stays on this computer)
              <input
                className={ui.input}
                type="file"
                accept="video/*"
                disabled={m.active}
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              />
            </label>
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
            <button
              type="button"
              className={`${ui.button} ${ui.primary}`}
              onClick={start}
              disabled={tab === "replay" && !file}
            >
              Start monitoring
            </button>
          ) : (
            <button
              type="button"
              className={ui.button}
              onClick={m.stop}
              disabled={m.phase.phase === "stopping"}
            >
              {m.phase.phase === "stopping" ? "Stopping…" : "Stop"}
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
            </dl>
            {m.stats && m.stats.fps < 10 && (
              <p className={ui.notice}>
                Pose estimation is slow on this device ({m.stats.fps.toFixed(0)} frames/s). For
                replays, choose a slower speed.
              </p>
            )}
          </section>
        </aside>
      </div>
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
