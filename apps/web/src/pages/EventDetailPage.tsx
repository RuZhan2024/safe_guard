import { useState } from "react";
import { Link, useParams } from "react-router";

import { ApiError } from "../api/client";
import { useEvent, useReview, useSkeleton } from "../api/queries";
import type { ReviewStatus } from "../api/types";
import { SkeletonPlayer } from "../components/SkeletonPlayer";
import ui from "../components/ui.module.css";
import { REVIEW_LABEL, formatTime, pct } from "./format";

export function EventDetailPage() {
  const id = Number(useParams().id);
  const event = useEvent(id);
  const skeleton = useSkeleton(id);
  const review = useReview(id);
  const [note, setNote] = useState<string | null>(null);

  if (event.isError) {
    const missing = event.error instanceof ApiError && event.error.status === 404;
    return (
      <p className={ui.error}>{missing ? "This event does not exist." : event.error.message}</p>
    );
  }
  if (!event.data) return <p>Loading…</p>;
  const ev = event.data;
  const currentNote = note ?? ev.review_note ?? "";
  const mark = (review_status: ReviewStatus) =>
    review.mutate({ review_status, review_note: currentNote || null });

  return (
    <div className={ui.stack}>
      <p style={{ margin: 0 }}>
        <Link to="/events">← Events</Link>
      </p>
      <h1>Fall detected {formatTime(ev.started_at)}</h1>
      <div className={ui.grid}>
        <section className={ui.card} aria-labelledby="e-clip" style={{ gridColumn: "span 2" }}>
          <h2 id="e-clip">Skeleton</h2>
          {skeleton.data && <SkeletonPlayer clip={skeleton.data} />}
          {skeleton.isError && (
            <p className={ui.muted}>No skeleton clip was stored for this event.</p>
          )}
        </section>
        <section className={`${ui.card} ${ui.stack}`} aria-labelledby="e-review">
          <h2 id="e-review">Review</h2>
          <p style={{ margin: 0 }}>
            Status: <strong>{REVIEW_LABEL[ev.review_status]}</strong>
          </p>
          <label className={ui.label}>
            Note
            <textarea
              className={ui.input}
              rows={3}
              maxLength={2000}
              value={currentNote}
              onChange={(e) => setNote(e.target.value)}
            />
          </label>
          <div className={ui.row}>
            <button
              type="button"
              className={`${ui.button} ${ui.primary}`}
              onClick={() => mark("confirmed")}
              disabled={review.isPending}
            >
              Confirm fall
            </button>
            <button
              type="button"
              className={ui.button}
              onClick={() => mark("false_alarm")}
              disabled={review.isPending}
            >
              False alarm
            </button>
            {ev.review_status !== "unreviewed" && (
              <button
                type="button"
                className={ui.button}
                onClick={() => mark("unreviewed")}
                disabled={review.isPending}
              >
                Undo
              </button>
            )}
          </div>
          {review.isError && <p className={ui.error}>{review.error.message}</p>}
          <dl className={ui.kv}>
            <dt>Source</dt>
            <dd>{ev.source}</dd>
            <dt>Peak score</dt>
            <dd>{pct(ev.peak)}</dd>
            <dt>Ended</dt>
            <dd>{ev.ended_at ? formatTime(ev.ended_at) : "–"}</dd>
            <dt>Model</dt>
            <dd>
              {ev.model_version} ({ev.preset})
            </dd>
          </dl>
        </section>
      </div>
    </div>
  );
}
