import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "e2e",
  timeout: 30000,
  use: {
    baseURL: process.env.NEUROROUTE_TEST_URL || "http://127.0.0.1:5173",
    headless: true,
    launchOptions: {
      executablePath:
        process.env.CHROME_PATH ||
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    },
  },
  reporter: [
    ["list"],
    ["json", { outputFile: "../docs/results/tests/browser-playwright.json" }],
  ],
  workers: 1,
});
