import { test, expect } from "@playwright/test";

test.beforeEach(async ({ context }, testInfo) => {
  const token = process.env.NEUROROUTE_TEST_RATE_SECRET;
  if (token) {
    await context.setExtraHTTPHeaders({
      "X-Test-Rate-Token": token,
      "X-Test-Bucket": testInfo.testId.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 40),
    });
  }
});

test("login UI, registration, persistence across restart, workspace restoration, logout, and Google OAuth redirect", async ({
  browser,
  baseURL,
}) => {
  const url = baseURL || "http://127.0.0.1:5173";
  const uniqueEmail = `e2e.auth.${Date.now()}@example.com`;
  const password = "StrongPassword123!";

  // 1. Fresh browser context -> verify login UI
  const context1 = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page1 = await context1.newPage();
  await page1.goto(url);

  await expect(page1.getByText("CognixRoute", { exact: true }).first()).toBeVisible();
  await page1.getByRole("button", { name: /Enter your workspace/i }).click();
  await expect(page1.getByRole("heading", { name: "Welcome", exact: true })).toBeVisible();
  await expect(page1.getByRole("button", { name: "Continue with Google" })).toBeVisible();
  await expect(page1.getByRole("button", { name: /Explore Demo Workspace/i })).toBeVisible();
  expect(
    await page1.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
  ).toBe(true);

  // 2. Register new account via UI
  await page1.getByRole("button", { name: "Create Account" }).click();
  await page1.getByLabel("Full Name").fill("E2E Reviewer");
  await page1.getByLabel("Email").fill(uniqueEmail);
  await page1.getByLabel("Password", { exact: true }).fill(password);
  await page1.getByLabel("Confirm Password", { exact: true }).fill(password);
  await page1.getByRole("button", { name: "Create Account" }).click();

  await expect(page1.getByRole("heading", { name: "Workspace overview" })).toBeVisible({
    timeout: 15000,
  });
  await expect(page1.locator(".profile")).toContainText("E2E Reviewer");

  // 3. Create conversation / inference & set user preference (Light theme)
  await page1.getByRole("button", { name: "New inference" }).click();
  await page1.getByLabel("What would you like to solve?").fill("Calculate 12*13.");
  await page1.getByRole("button", { name: "Run inference", exact: true }).click();
  await expect(page1.locator(".answer-scroll > .rendered-response")).toContainText(
    "Final answer: 156",
    { timeout: 15000 },
  );

  await page1.getByRole("button", { name: "Settings", exact: false }).first().click();
  await page1.getByRole("button", { name: "Light" }).click();
  await expect(page1.locator("html")).toHaveAttribute("data-theme", "light");

  // Persist browser storage state to simulate closing & restarting browser
  const storageState = await context1.storageState();
  await context1.close();

  // 4. Reopen in a brand-new browser context (simulates browser restart)
  const context2 = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    storageState,
  });
  const page2 = await context2.newPage();
  await page2.goto(url);

  // Automatic login & restored preferences + conversation history
  await expect(page2.getByRole("heading", { name: "Workspace overview" })).toBeVisible({
    timeout: 15000,
  });
  await expect(page2.locator(".profile")).toContainText("E2E Reviewer");
  await expect(page2.locator("html")).toHaveAttribute("data-theme", "light");

  await page2.getByRole("button", { name: "Execution Traces" }).click();
  await expect(page2.locator(".activity-list")).toContainText("Calculate 12*13.");

  // 5. Secure logout
  await page2.getByRole("button", { name: "Sign out" }).click();
  await page2.getByRole("button", { name: /Enter your workspace/i }).click({ timeout: 10000 });
  await expect(page2.getByRole("heading", { name: "Welcome", exact: true })).toBeVisible({
    timeout: 10000,
  });

  // Confirm reload after logout stays logged out
  await page2.reload();
  await page2.getByRole("button", { name: /Enter your workspace/i }).click({ timeout: 10000 });
  await expect(page2.getByRole("heading", { name: "Welcome", exact: true })).toBeVisible({
    timeout: 10000,
  });

  // 6. Existing user email/password login restores workspace
  await page2.getByLabel("Email").fill(uniqueEmail);
  await page2.getByLabel("Password", { exact: true }).fill(password);
  await page2.getByRole("button", { name: "Sign In" }).click();
  await expect(page2.getByRole("heading", { name: "Workspace overview" })).toBeVisible({
    timeout: 15000,
  });
  await page2.getByRole("button", { name: "Execution Traces" }).click();
  await expect(page2.locator(".activity-list")).toContainText("Calculate 12*13.");

  // Sign out before testing Google OAuth
  await page2.getByRole("button", { name: "Sign out" }).click();
  await page2.getByRole("button", { name: /Enter your workspace/i }).click({ timeout: 10000 });
  await expect(page2.getByRole("heading", { name: "Welcome", exact: true })).toBeVisible();

  // 7. Click "Continue with Google" and inspect official Google OAuth navigation
  const googlePromise = page2.waitForURL(/accounts\.google\.com/, { timeout: 15000 });
  await page2.getByRole("button", { name: "Continue with Google" }).click();
  await googlePromise;

  const googleUrl = page2.url();
  expect(googleUrl).toContain("accounts.google.com");
  const bodyText = (await page2.locator("body").innerText()).trim();
  expect(bodyText.length).toBeGreaterThan(0);
  console.log("Google OAuth host:", new URL(googleUrl).hostname);

  await context2.close();
});
