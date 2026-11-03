import { type FormEvent, useState } from "react";

import {
  useCaregiverMutations,
  useCaregivers,
  useModel,
  useSaveSettings,
  useSettings,
} from "../api/queries";
import ui from "../components/ui.module.css";

export function SettingsPage() {
  const settings = useSettings();
  const save = useSaveSettings();
  const caregivers = useCaregivers();
  const cg = useCaregiverMutations();
  const model = useModel();
  const [name, setName] = useState("");
  const [chat, setChat] = useState("");

  const add = (e: FormEvent) => {
    e.preventDefault();
    cg.add.mutate(
      { name, telegram_chat_id: chat, enabled: true },
      {
        onSuccess: () => {
          setName("");
          setChat("");
        },
      },
    );
  };

  return (
    <div className={ui.stack}>
      <h1>Settings</h1>

      <section className={`${ui.card} ${ui.stack}`} aria-labelledby="s-notify">
        <h2 id="s-notify">Notifications</h2>
        {settings.data && !settings.data.telegram_configured && (
          <p className={ui.notice}>
            Telegram is not set up on the server (SG_TELEGRAM_BOT_TOKEN), so caregivers are not
            messaged. Events are still recorded.
          </p>
        )}
        <label className={ui.row}>
          <input
            type="checkbox"
            checked={settings.data?.notifications_enabled ?? false}
            disabled={!settings.data || save.isPending}
            onChange={(e) => save.mutate({ notifications_enabled: e.target.checked })}
          />
          Message caregivers when a fall is detected
        </label>
      </section>

      <section className={`${ui.card} ${ui.stack}`} aria-labelledby="s-cg">
        <h2 id="s-cg">Caregivers</h2>
        {caregivers.data?.length ? (
          <table className={ui.table}>
            <thead>
              <tr>
                <th>Name</th>
                <th>Telegram chat id</th>
                <th>Notify</th>
                <th>
                  <span className="visually-hidden">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {caregivers.data.map((c) => (
                <tr key={c.id}>
                  <td>{c.name}</td>
                  <td>{c.telegram_chat_id}</td>
                  <td>
                    <input
                      type="checkbox"
                      aria-label={`Notify ${c.name}`}
                      checked={c.enabled}
                      onChange={(e) =>
                        cg.update.mutate({ id: c.id, body: { enabled: e.target.checked } })
                      }
                    />
                  </td>
                  <td>
                    <button
                      type="button"
                      className={`${ui.button} ${ui.danger}`}
                      onClick={() => cg.remove.mutate(c.id)}
                    >
                      Remove
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className={ui.muted}>No caregivers yet.</p>
        )}
        <form className={ui.row} onSubmit={add} aria-label="Add caregiver">
          <label className={ui.label}>
            Name
            <input
              className={ui.input}
              required
              maxLength={120}
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </label>
          <label className={ui.label}>
            Telegram chat id
            <input
              className={ui.input}
              required
              maxLength={64}
              pattern="-?[0-9A-Za-z_@]+"
              value={chat}
              onChange={(e) => setChat(e.target.value)}
            />
          </label>
          <button
            type="submit"
            className={ui.button}
            style={{ alignSelf: "flex-end" }}
            disabled={cg.add.isPending}
          >
            Add
          </button>
        </form>
        {cg.add.isError && <p className={ui.error}>{cg.add.error.message}</p>}
        <div className={ui.row}>
          <button
            type="button"
            className={ui.button}
            onClick={() => cg.test.mutate()}
            disabled={cg.test.isPending || !settings.data?.telegram_configured}
          >
            Send a test message
          </button>
          {cg.test.isError && <span className={ui.error}>{cg.test.error.message}</span>}
          {cg.test.data && (
            <span>
              {cg.test.data.length === 0
                ? "No enabled caregivers."
                : cg.test.data
                    .map((r) => {
                      const c = caregivers.data?.find((x) => x.id === r.caregiver_id);
                      return `${c?.name ?? r.caregiver_id}: ${r.ok ? "sent" : `failed (${r.error})`}`;
                    })
                    .join("; ")}
            </span>
          )}
        </div>
      </section>

      <section className={ui.card} aria-labelledby="s-model">
        <h2 id="s-model">Model</h2>
        {model.data && (
          <>
            <dl className={ui.kv}>
              <dt>Version</dt>
              <dd>
                {model.data.name} {model.data.version}
              </dd>
              <dt>Alert preset</dt>
              <dd>
                {model.data.preset} (fixed; enter {model.data.policy.enter_threshold}, confirm{" "}
                {model.data.policy.confirm_s} s, cooldown {model.data.policy.cooldown_s} s)
              </dd>
              <dt>Pose model</dt>
              <dd>
                {model.data.pose_model.name} v{model.data.pose_model.version}
              </dd>
            </dl>
            <h3 style={{ marginTop: "1rem" }}>Acceptance targets</h3>
            <ul>
              {model.data.gates.map((g) => (
                <li key={g.name}>
                  {g.passed ? "Met" : "Not met"}: {g.name} ({g.detail})
                </li>
              ))}
            </ul>
            {model.data.accepted_failed_gates && (
              <p className={ui.muted}>Accepted because: {model.data.accepted_failed_gates}</p>
            )}
          </>
        )}
      </section>
    </div>
  );
}
