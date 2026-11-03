import { type FormEvent, useState } from "react";
import { Navigate, useLocation, useNavigate } from "react-router";

import { useLogin, useMe } from "../api/queries";
import ui from "../components/ui.module.css";

export function LoginPage() {
  const me = useMe();
  const login = useLogin();
  const navigate = useNavigate();
  const location = useLocation();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const from = (location.state as { from?: string } | null)?.from ?? "/";

  if (me.data) return <Navigate to={from} replace />;

  const submit = (e: FormEvent) => {
    e.preventDefault();
    login.mutate({ email, password }, { onSuccess: () => navigate(from, { replace: true }) });
  };

  return (
    <main style={{ maxWidth: "22rem", margin: "12vh auto", padding: "1rem" }}>
      <form className={`${ui.card} ${ui.stack}`} onSubmit={submit} aria-labelledby="login-title">
        <h1 id="login-title">Safe Guard</h1>
        <label className={ui.label}>
          Email
          <input
            className={ui.input}
            type="email"
            autoComplete="username"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
          />
        </label>
        <label className={ui.label}>
          Password
          <input
            className={ui.input}
            type="password"
            autoComplete="current-password"
            required
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
        </label>
        {login.isError && (
          <p className={ui.error} role="alert">
            {login.error.message}
          </p>
        )}
        <button type="submit" className={`${ui.button} ${ui.primary}`} disabled={login.isPending}>
          {login.isPending ? "Logging in…" : "Log in"}
        </button>
      </form>
    </main>
  );
}
