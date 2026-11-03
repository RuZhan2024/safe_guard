import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { RouterProvider, createMemoryRouter } from "react-router";

import { makeQueryClient, routes } from "./routes";

function renderAt(path: string) {
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  render(
    <QueryClientProvider client={makeQueryClient()}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  );
}

function mockFetch(handler: (url: string) => [number, unknown]) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const [status, body] = handler(String(input));
      return new Response(JSON.stringify(body), {
        status,
        headers: { "Content-Type": "application/json" },
      });
    }),
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("App", () => {
  it("sends visitors who are not logged in to the login page", async () => {
    mockFetch(() => [401, { detail: "not logged in" }]);
    renderAt("/events");
    expect(await screen.findByRole("heading", { name: "Safe Guard" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Log in" })).toBeInTheDocument();
  });

  it("shows the dashboard to a logged-in user", async () => {
    mockFetch((url) => {
      if (url.endsWith("/api/auth/me")) return [200, { email: "admin@example.com" }];
      if (url.includes("/api/events")) return [200, { items: [], total: 0 }];
      if (url.endsWith("/api/health"))
        return [200, { status: "ok", version: "0.1.0", model_version: "m" }];
      return [404, { detail: "not found" }];
    });
    renderAt("/");
    expect(await screen.findByRole("heading", { name: "Dashboard" })).toBeInTheDocument();
    expect(await screen.findByText("No falls detected today.")).toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: "Main" })).toBeInTheDocument();
  });
});
