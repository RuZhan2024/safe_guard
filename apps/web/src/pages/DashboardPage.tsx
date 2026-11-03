import { Link } from "react-router";

import { useEvents, useHealth, useModel } from "../api/queries";
import ui from "../components/ui.module.css";
import { REVIEW_LABEL, formatTime, startOfToday } from "./format";

export function DashboardPage() {
  const health = useHealth();
  const model = useModel();
  const today = useEvents({ since: startOfToday(), limit: 5 });
  const unreviewed = useEvents({ review_status: "unreviewed", limit: 1 });

  return (
    <div className={ui.stack}>
      <h1>Dashboard</h1>
      <div className={ui.grid}>
        <section className={ui.card} aria-labelledby="d-today">
          <h2 id="d-today">Today</h2>
          <p style={{ fontSize: "2rem", margin: 0, fontWeight: 700 }}>{today.data?.total ?? "–"}</p>
          <p className={ui.muted}>falls detected since midnight</p>
          <Link to="/events">All events</Link>
        </section>
        <section className={ui.card} aria-labelledby="d-review">
          <h2 id="d-review">To review</h2>
          <p style={{ fontSize: "2rem", margin: 0, fontWeight: 700 }}>
            {unreviewed.data?.total ?? "–"}
          </p>
          <p className={ui.muted}>events not yet confirmed or dismissed</p>
          <Link to="/events?review_status=unreviewed">Review</Link>
        </section>
        <section className={ui.card} aria-labelledby="d-system">
          <h2 id="d-system">System</h2>
          <dl className={ui.kv}>
            <dt>Server</dt>
            <dd>{health.isSuccess ? "online" : health.isError ? "unreachable" : "…"}</dd>
            <dt>Model</dt>
            <dd>{model.data ? `${model.data.name} ${model.data.version}` : "…"}</dd>
            <dt>Alert preset</dt>
            <dd>{model.data?.preset ?? "…"}</dd>
          </dl>
          <p style={{ marginBottom: 0 }}>
            <Link to="/monitor">Start monitoring</Link>
          </p>
        </section>
      </div>
      <section className={ui.card} aria-labelledby="d-recent">
        <h2 id="d-recent">Today's events</h2>
        {today.data?.items.length ? (
          <table className={ui.table}>
            <thead>
              <tr>
                <th>Time</th>
                <th>Source</th>
                <th>Review</th>
              </tr>
            </thead>
            <tbody>
              {today.data.items.map((ev) => (
                <tr key={ev.id}>
                  <td>
                    <Link to={`/events/${ev.id}`}>{formatTime(ev.started_at)}</Link>
                  </td>
                  <td>{ev.source}</td>
                  <td>{REVIEW_LABEL[ev.review_status]}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className={ui.muted}>No falls detected today.</p>
        )}
      </section>
    </div>
  );
}
