import { Link, isRouteErrorResponse, useRouteError } from "react-router";

import ui from "../components/ui.module.css";

export function ErrorPage() {
  const error = useRouteError();
  const notFound = !error || (isRouteErrorResponse(error) && error.status === 404);
  return (
    <main style={{ padding: "2rem" }}>
      <h1>{notFound ? "Page not found" : "Something went wrong"}</h1>
      {!notFound && (
        <p className={ui.error}>{error instanceof Error ? error.message : String(error)}</p>
      )}
      <Link to="/">Back to the dashboard</Link>
    </main>
  );
}
