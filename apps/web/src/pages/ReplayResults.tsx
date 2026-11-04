import { Link } from "react-router";

import type { ReplayClip } from "../api/types";
import ui from "../components/ui.module.css";

export interface ClipResult {
  clip: ReplayClip;
  eventIds: number[];
}

const isCorrect = (r: ClipResult): boolean | null =>
  r.clip.label === "fall"
    ? r.eventIds.length > 0
    : r.clip.label === "adl"
      ? r.eventIds.length === 0
      : null;

/** Clip-by-clip outcome of replayed recordings, scored as in the evaluation (per clip). */
export function ReplayResults({ results, running }: { results: ClipResult[]; running: boolean }) {
  const scored = results.filter((r) => isCorrect(r) !== null);
  const correct = scored.filter((r) => isCorrect(r)).length;
  return (
    <section className={ui.card} aria-labelledby="replay-results">
      <h2 id="replay-results">Replay results</h2>
      <p style={{ marginTop: 0 }}>
        <strong>
          {correct} of {scored.length}
        </strong>{" "}
        clips handled correctly{running ? " so far" : ""}. A fall clip is correct if it raised an
        alert; an everyday-activity clip if it raised none.
      </p>
      <table className={ui.table}>
        <thead>
          <tr>
            <th>Clip</th>
            <th>Expected</th>
            <th>Result</th>
            <th>Correct</th>
          </tr>
        </thead>
        <tbody>
          {results.map((r) => {
            const ok = isCorrect(r);
            return (
              <tr key={r.clip.id}>
                <td>{r.clip.name}</td>
                <td>
                  {r.clip.label === "fall" ? "fall" : r.clip.label === "adl" ? "no fall" : "?"}
                </td>
                <td>
                  {r.eventIds.length === 0
                    ? "no alert"
                    : r.eventIds.map((id, i) => (
                        <span key={id}>
                          {i > 0 && ", "}
                          <Link to={`/events/${id}`}>alert #{id}</Link>
                        </span>
                      ))}
                </td>
                <td>
                  {ok === null ? (
                    "–"
                  ) : ok ? (
                    <span style={{ color: "var(--ok)" }}>yes</span>
                  ) : (
                    <span className={ui.error}>no</span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}
