import { NavLink, Navigate, Outlet, useLocation } from "react-router";

import { useLogout, useMe } from "../api/queries";
import ui from "../components/ui.module.css";
import styles from "./AppLayout.module.css";

const LINKS = [
  { to: "/", label: "Dashboard", end: true },
  { to: "/monitor", label: "Monitor" },
  { to: "/events", label: "Events" },
  { to: "/settings", label: "Settings" },
];

/** Page frame for logged-in users; sends everyone else to the login page. */
export function AppLayout() {
  const me = useMe();
  const logout = useLogout();
  const location = useLocation();
  if (me.isPending) return <p className={styles.loading}>Loading…</p>;
  if (me.isError) {
    return (
      <p className={`${styles.loading} ${ui.error}`}>Cannot reach the server: {me.error.message}</p>
    );
  }
  if (!me.data) return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  return (
    <div className={styles.shell}>
      <a href="#main" className={styles.skip}>
        Skip to content
      </a>
      <header className={styles.header}>
        <span className={styles.brand}>Safe Guard</span>
        <nav aria-label="Main" className={styles.nav}>
          {LINKS.map((l) => (
            <NavLink
              key={l.to}
              to={l.to}
              end={l.end}
              className={({ isActive }) =>
                isActive ? `${styles.link} ${styles.active}` : styles.link
              }
            >
              {l.label}
            </NavLink>
          ))}
        </nav>
        <div className={styles.user}>
          <span className={ui.muted}>{me.data.email}</span>
          <button type="button" className={ui.button} onClick={() => logout.mutate()}>
            Log out
          </button>
        </div>
      </header>
      <main id="main" className={styles.main}>
        <Outlet />
      </main>
    </div>
  );
}
