// End-to-end test (M5-11): the built app and the real API with the promoted model bundle.
// Start the stack first (e.g. the Docker image, or `python tasks.py api` after `npm run
// build`), then: SG_E2E_PASSWORD=<admin password> npm run e2e
import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  testMatch: "*.e2e.ts",
  timeout: 180_000,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: process.env.SG_E2E_URL ?? "http://127.0.0.1:8000",
    trace: "retain-on-failure",
    video: "retain-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
});
