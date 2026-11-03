import { Link, useSearchParams } from "react-router";

import { useEvents } from "../api/queries";
import type { ReviewStatus } from "../api/types";
import ui from "../components/ui.module.css";
import { REVIEW_LABEL, formatTime, pct } from "./format";

const PAGE = 25;
const STATUSES: ReviewStatus[] = ["unreviewed", "confirmed", "false_alarm"];

export function EventsPage() {
  const [params, setParams] = useSearchParams();
  const raw = params.get("review_status");
  const status = STATUSES.find((s) => s === raw);
  const page = Math.max(0, Number(params.get("page") ?? 0) || 0);
  const events = useEvents({ review_status: status, limit: PAGE, offset: page * PAGE });
  const total = events.data?.total ?? 0;

  const set = (key: string, value: string | null) => {
    const next = new URLSearchParams(params);
    if (value === null || value === "") next.delete(key);
    else next.set(key, value);
    if (key !== "page") next.delete("page");
    setParams(next);
  };

  return (
    <div className={ui.stack}>
      <h1>Events</h1>
      <div className={ui.row}>
        <label className={ui.label}>
          Review status
          <select
            className={ui.select}
            value={status ?? ""}
            onChange={(e) => set("review_status", e.target.value)}
          >
            <option value="">All</option>
            {STATUSES.map((s) => (
              <option key={s} value={s}>
                {REVIEW_LABEL[s]}
              </option>
            ))}
          </select>
        </label>
      </div>
      <section className={ui.card}>
        {events.isError && <p className={ui.error}>{events.error.message}</p>}
        {events.data && events.data.items.length === 0 && (
          <p className={ui.muted}>No events{status ? " with this status" : ""}.</p>
        )}
        {events.data && events.data.items.length > 0 && (
          <table className={ui.table}>
            <thead>
              <tr>
                <th>Time</th>
                <th>Source</th>
                <th>Peak</th>
                <th>Review</th>
              </tr>
            </thead>
            <tbody>
              {events.data.items.map((ev) => (
                <tr key={ev.id}>
                  <td>
                    <Link to={`/events/${ev.id}`}>{formatTime(ev.started_at)}</Link>
                  </td>
                  <td>{ev.source}</td>
                  <td>{pct(ev.peak)}</td>
                  <td>{REVIEW_LABEL[ev.review_status]}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
      {total > PAGE && (
        <nav className={ui.row} aria-label="Pages">
          <button
            type="button"
            className={ui.button}
            disabled={page === 0}
            onClick={() => set("page", String(page - 1))}
          >
            Previous
          </button>
          <span className={ui.muted}>
            Page {page + 1} of {Math.ceil(total / PAGE)}
          </span>
          <button
            type="button"
            className={ui.button}
            disabled={(page + 1) * PAGE >= total}
            onClick={() => set("page", String(page + 1))}
          >
            Next
          </button>
        </nav>
      )}
    </div>
  );
}
