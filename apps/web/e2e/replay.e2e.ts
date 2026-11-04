// Replays a recorded fall and an everyday activity through the whole product: login, a
// monitoring session over the WebSocket, scoring with the promoted bundle, alerts, the
// event page and its review. Pose estimation is replaced by the clips' recorded skeletons
// (fixtures/*.json, played against blank videos of the same length) so the test is
// deterministic and needs no camera footage; see fixtures/README.md.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { type Page, expect, test } from "@playwright/test";

const EMAIL = process.env.SG_E2E_EMAIL ?? "admin@example.com";
const PASSWORD = process.env.SG_E2E_PASSWORD ?? "";
const fixture = (name: string) => fileURLToPath(new URL(`./fixtures/${name}`, import.meta.url));

test.skip(!PASSWORD, "set SG_E2E_PASSWORD to the admin password of the running instance");

async function login(page: Page) {
  await page.goto("/login");
  await page.getByLabel("Email").fill(EMAIL);
  await page.getByLabel("Password").fill(PASSWORD);
  await page.getByRole("button", { name: "Log in" }).click();
  await expect(page).not.toHaveURL(/\/login/);
}

/** Replays one fixture and returns the links of the falls raised in that session. */
async function replay(page: Page, name: "fall" | "adl") {
  const poses: unknown = JSON.parse(readFileSync(fixture(`${name}.json`), "utf-8"));
  await page.evaluate((f) => {
    (window as unknown as { __SG_POSE_FIXTURE__: unknown }).__SG_POSE_FIXTURE__ = f;
  }, poses);
  await page
    .getByLabel("Video file (stays on this computer)")
    .setInputFiles(fixture(`${name}.webm`));
  await page.getByRole("button", { name: "Start monitoring" }).click();
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
  // the run ends with the video (about 20 s); the server raises any pending alert on close
  await expect(page.getByRole("button", { name: "Start monitoring" })).toBeVisible({
    timeout: 120_000,
  });
  return page.getByRole("region", { name: "Falls this session" }).getByRole("link");
}

test("a fall raises an alert, an everyday activity does not, and the alert can be reviewed", async ({
  page,
}) => {
  await login(page);
  await page.goto("/monitor");
  await page.getByRole("tab", { name: "Replay a video" }).click();
  await page.getByRole("combobox", { name: "Video", exact: true }).selectOption("file");

  const falls = await replay(page, "fall");
  await expect(falls).toHaveCount(1);
  const href = await falls.first().getAttribute("href");
  expect(href).toMatch(/^\/events\/\d+$/);

  const none = await replay(page, "adl");
  await expect(none).toHaveCount(0);
  await expect(page.getByRole("region", { name: "Falls this session" })).toContainText("None.");

  await page.goto(href!);
  await expect(page.getByRole("heading", { name: /Fall detected/ })).toBeVisible();
  await expect(page.getByLabel(/Skeleton at/)).toBeVisible();
  await page.getByRole("button", { name: "Confirm fall" }).click();
  await expect(page.getByText("Confirmed fall")).toBeVisible();
});
