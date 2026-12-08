import { test, expect } from "@playwright/test";
import path from "node:path";

// Run against a dedicated test database: real cookie authentication for each isolated case.
test.beforeEach(async({context}, testInfo)=>{
  const token = process.env.NEUROROUTE_TEST_RATE_SECRET;
  if (token) {
    await context.setExtraHTTPHeaders({
      "X-Test-Rate-Token": token,
      "X-Test-Bucket": testInfo.testId.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 40),
    });
  }
  const response=await context.request.post('/api/auth/register',{data:{full_name:'Workspace regression',email:`workspace.${Date.now()}.${Math.random().toString(36).slice(2)}@example.com`,password:'RegressionPassword98465!',remember_me:true}});
  expect(response.status()).toBe(201);
});

const SAMPLES = path.resolve(process.cwd(), "../datasets/samples");

for (const [width, height] of [
  [1440, 900],
  [1280, 800],
  [768, 1024],
  [390, 844],
]) {
  test(`responsive navigation ${width}`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    await page.goto("/");
    await expect(page.getByRole("heading", { name: "Workspace overview" })).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    await page.screenshot({ path: `../docs/screenshots/overview-${width}.png`, fullPage: true });
    if (width <= 800) await page.getByRole("button", { name: "Open navigation" }).click();
    await page.getByRole("button", { name: "Inference Studio", exact: false }).first().click();
    await expect(page.getByLabel("What would you like to solve?")).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  });
}

test("live mode: local tools need no model, compound interest and conversion are correct", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/");
  await page.getByRole("button", { name: "New inference" }).click();
  const box = page.getByLabel("What would you like to solve?");
  await page.getByRole("button", { name: "Compound interest" }).click();
  await page.getByRole("button", { name: "Run inference", exact: true }).click();
  await expect(page.locator(".answer-scroll > .rendered-response")).toContainText("₹23,466.40", { timeout: 15000 });
  await expect(page.locator(".answer-scroll > .rendered-response")).toContainText("₹73,466.40");
  await expect(page.locator(".inspector")).toContainText("Calculator");
  await expect(page.locator(".route-metrics")).toContainText(/Tool calls\s*1/);
  await box.fill("Convert 5 km to m");
  await page.getByRole("button", { name: "Run inference", exact: true }).click();
  await expect(page.locator(".answer-scroll > .rendered-response")).toContainText("5,000 m", { timeout: 15000 });
  await expect(page.locator(".answer-scroll > .rendered-response")).not.toContainText("principal");
  await expect(page.locator(".react-flow__node")).toHaveCount(4);
  await page.screenshot({ path: "../docs/screenshots/studio-conversion-1440.png", fullPage: true });
  await page.locator(".react-flow__node").first().click();
  await expect(page.locator(".node-detail")).toContainText("parse");
  await box.fill("Calculate 12*13.");
  await page.getByRole("button", { name: "Run inference", exact: true }).click();
  await expect(page.locator(".answer-scroll > .rendered-response")).toContainText("Final answer: 156", { timeout: 15000 });
});

test("live mode: document upload, grounded calculation and absent fact", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/");
  await page.getByRole("button", { name: "Knowledge Base" }).click();
  await page.getByLabel("Upload knowledge files").setInputFiles(path.join(SAMPLES, "sample_company_policy.txt"));
  await expect(page.locator(".doc-row").first()).toContainText("sample_company_policy.txt", { timeout: 10000 });
  await page.getByLabel("Retrieval question").fill("probation period");
  await page.getByRole("button", { name: "Retrieve evidence" }).click();
  await expect(page.locator(".evidence").first()).toContainText("90 days");
  await page.getByRole("button", { name: "Inference Studio" }).first().click();
  await page.getByRole("button", { name: "Document + calculator" }).click();
  await page.getByRole("button", { name: "Run inference", exact: true }).click();
  await expect(page.locator(".answer-scroll > .rendered-response")).toContainText("6,84,500", { timeout: 15000 });
  await expect(page.locator(".answer-scroll > .rendered-response")).toContainText("Learning and Development");
  await page.screenshot({ path: "../docs/screenshots/studio-document-calc-1440.png", fullPage: true });
  await page.getByRole("button", { name: "Missing evidence" }).click();
  await page.getByRole("button", { name: "Run inference", exact: true }).click();
  await expect(page.locator(".answer-scroll > .rendered-response")).toContainText("does not contain", { timeout: 15000 });
});

test("sandbox: labelled fault injection escalates through a revised route", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/");
  await page.getByLabel("Execution mode").selectOption("sandbox");
  await page.getByRole("button", { name: "New inference" }).click();
  await page.getByRole("button", { name: "Safe calculation" }).click();
  await page.getByLabel(/Controlled fault injection/).selectOption("invalid_tool_args");
  await page.getByRole("button", { name: "Run inference", exact: true }).click();
  await expect(page.locator(".answer-scroll > .rendered-response")).toContainText("156", { timeout: 15000 });
  await expect(page.locator(".inspector")).toContainText("Fallback / escalation history");
  await expect(page.locator(".inspector")).toContainText("llm-extract");
  await page.screenshot({ path: "../docs/screenshots/studio-escalation-sandbox-1440.png", fullPage: true });
});

test("benchmark arena runs the smoke dataset in sandbox and exports", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/");
  await page.getByLabel("Execution mode").selectOption("sandbox");
  await page.getByRole("button", { name: "Benchmark Arena" }).click();
  await expect(page.getByRole("button", { name: "Run benchmark" })).toBeEnabled({ timeout: 15000 });
  await page.getByRole("button", { name: "Run benchmark" }).click();
  await expect(page.getByText("Measured comparison")).toBeVisible({ timeout: 60000 });
  await expect(page.getByText(/Individual results/)).toBeVisible();
  const dl = page.waitForEvent("download");
  await page.getByRole("button", { name: "JSON" }).click();
  expect((await dl).suggestedFilename()).toMatch(/benchmark-.*\.json/);
  await page.screenshot({ path: "../docs/screenshots/benchmark-sandbox-1440.png", fullPage: true });
});
