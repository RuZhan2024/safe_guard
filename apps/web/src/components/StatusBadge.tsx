import type { MonitorState } from "../monitor/protocol";
import styles from "./StatusBadge.module.css";

const TEXT: Record<MonitorState | "off" | "connecting", string> = {
  normal: "Normal",
  watch: "Watching",
  fall: "Fall detected",
  off: "Not monitoring",
  connecting: "Connecting…",
};

export function StatusBadge({ state }: { state: MonitorState | "off" | "connecting" }) {
  return (
    <span className={`${styles.badge} ${styles[state]}`} role="status" aria-live="polite">
      <span className={styles.dot} aria-hidden="true" />
      {TEXT[state]}
    </span>
  );
}
