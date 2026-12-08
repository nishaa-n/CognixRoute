import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const require = createRequire(path.join(ROOT, "frontend/package.json"));
const { chromium } = require("@playwright/test");
const APP_URL = process.env.NEUROROUTE_TEST_URL || "http://127.0.0.1:5173";
const SHOTS = path.join(ROOT, "docs/screenshots/spectov_final");
fs.mkdirSync(SHOTS, { recursive: true });

const report = {
  url: APP_URL,
  timestamp: new Date().toISOString(),
  checks: [],
  api_cross_check: {},
  failures: [],
};

function ok(name, passed, detail = {}) {
  report.checks.push({ name, passed: Boolean(passed), ...detail });
  if (!passed) report.failures.push({ name, ...detail });
  console.log(`${passed ? "PASS" : "FAIL"} | ${name} | ${JSON.stringify(detail)}`);
}

async function runStudioPrompt(page, label, promptText, opts = {}) {
  const { waitMs = 70000, expectSubstrings = [], docName = null, attachFile = null, maxCalls = null, fault = null, mode = "live", providerMode = null } = opts;

  await page.getByRole("button", { name: /Inference Studio/i }).click();
  if (providerMode) {
    await page.getByLabel("Inference provider").selectOption(providerMode);
  }
  await page.getByLabel("Execution mode").selectOption(mode);
  if (fault) {
    await page.getByLabel(/Controlled fault injection/i).selectOption(fault);
  } else if (mode === "sandbox") {
    await page.getByLabel(/Controlled fault injection/i).selectOption("");
  }

  // Clear existing attachments and docs
  const removeChips = page.locator(".file-chip button");
  while (await removeChips.count()) {
    await removeChips.first().click();
  }
  const removeDocs = page.getByRole("button", { name: "Remove source" });
  while (await removeDocs.count()) {
    await removeDocs.first().click();
  }

  if (docName) {
    const sel = page.getByLabel("Add knowledge source");
    const optVal = await sel.locator("option", { hasText: docName }).first().getAttribute("value");
    if (optVal) await sel.selectOption(optVal);
  }
  if (attachFile) {
    const input = page.locator('.upload-inline input[type="file"]');
    await input.setInputFiles(attachFile);
    await page.locator(".file-chip").first().waitFor({ timeout: 15000 });
  }
  if (maxCalls !== null) {
    await page.getByLabel("Max model calls").fill(String(maxCalls));
  }

  await page.locator("#prompt").fill(promptText);
  await page.getByRole("button", { name: "Run inference", exact: true }).click();
  await page.getByRole("button", { name: "Inference running…" }).waitFor({ state: "hidden", timeout: waitMs }).catch(() => {});
  await page.waitForTimeout(400);

  // Pull trace telemetry directly from authenticated /api/runs via page evaluate so UI <-> Backend telemetry matches 1-to-1
  const runs = await page.evaluate(async (m) => {
    const r = await fetch(`/api/runs?mode=${encodeURIComponent(m)}`, { credentials: "include" });
    return r.ok ? r.json() : [];
  }, mode);
  const latest = Array.isArray(runs) && runs[0] ? runs[0] : {};
  const answerUi = await page.locator(".answer-scroll").innerText().catch(() => "");
  const hasGraph = (await page.locator(".react-flow__node").count()) > 0 || (await page.locator(".execution-stage-graph").count()) > 0;
  const matched = expectSubstrings.every((s) => (answerUi + " " + (latest.answer || "") + " " + (latest.termination || "")).toLowerCase().includes(s.toLowerCase()));

  ok(label, matched && (!expectSubstrings.length || answerUi.length > 0), {
    prompt: promptText.slice(0, 72),
    status: latest.status,
    route: latest.plans?.at(-1)?.id || latest.route || null,
    provider_attempts: latest.provider_attempts,
    duration_ms: latest.duration_ms,
    tokens: latest.tokens,
    cost_usd: latest.cost_usd,
    confidence_status: latest.confidence?.status,
    confidence_score: latest.confidence?.score,
    has_graph: hasGraph,
    ui_snippet: answerUi.replace(/\s+/g, " ").slice(0, 140),
  });

  if (maxCalls !== null) {
    await page.getByLabel("Max model calls").fill("6");
  }
  if (mode !== "live") {
    await page.getByLabel("Execution mode").selectOption("live");
  }
  return { latest, answerUi };
}

(async () => {
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  });
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
  const page = await ctx.newPage();

  const consoleErrors = [];
  page.on("dialog", (d) => d.accept());
  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text());
  });

  // 1. Auth: Register / Sign in
  await page.goto(APP_URL, { waitUntil: "domcontentloaded" });
  const email = `spectov.verify.${Date.now()}@example.com`;
  const pass = "SpectoV-Verify-2026!";
  await page.getByRole("button", { name: "Create account" }).click();
  await page.locator("#cr-register-name").fill("SpectoV Verifier");
  await page.locator("#cr-register-email").fill(email);
  await page.locator("#cr-register-password").fill(pass);
  await page.locator("#cr-register-confirm").fill(pass);
  await page.locator('button[type="submit"]').click();
  await page.getByRole("button", { name: "Overview" }).waitFor({ timeout: 15000 });
  ok("auth_register_and_overview", true, { email });
  await page.screenshot({ path: path.join(SHOTS, "01_overview.png") });

  // 2. Model Registry
  await page.getByRole("button", { name: "Model Registry" }).click();
  await page.locator(".registry-card").first().waitFor({ timeout: 10000 });
  const regCount = await page.locator(".registry-card").count();
  const regApi = await page.evaluate(async () => (await fetch("/api/registry", { credentials: "include" })).json());
  const regLen = Array.isArray(regApi) ? regApi.length : (regApi.components || []).length;
  ok("model_registry", regCount >= 8 && regLen >= 8, { cards: regCount, api_components: regLen });
  await page.screenshot({ path: path.join(SHOTS, "02_model_registry.png") });

  // 3. Adaptive Learning (verify inactive experimental models & calibration status)
  await page.getByRole("button", { name: "Adaptive Learning" }).click();
  await page.waitForTimeout(800);
  const learnText = await page.locator("main").innerText();
  const learnApi = await page.evaluate(async () => {
    const l = await (await fetch("/api/learning/status", { credentials: "include" })).json();
    const x = await (await fetch("/api/learning/experimental/status", { credentials: "include" })).json();
    return { l, x };
  });
  report.api_cross_check.learning = {
    provider_calibration_hybrid: learnApi.l?.provider_calibration?.HYBRID_FREE || null,
    provider_calibration_local_status: learnApi.l?.provider_calibration?.LOCAL_ONLY?.status || null,
    experimental_production_active: learnApi.x?.production_active,
    experimental_deployment_eligible: learnApi.x?.deployment_eligible,
    pending_review_labels: learnApi.x?.pending_review_labels,
    answer_calibration_active: learnApi.x?.answer_calibration?.active,
  };
  ok("adaptive_learning_safeguards", learnApi.x?.production_active === false && learnApi.x?.answer_calibration?.active === true && learnApi.l?.provider_calibration?.HYBRID_FREE?.status === "active", {
    ui_has_text: learnText.length > 50,
    ...report.api_cross_check.learning,
  });
  await page.screenshot({ path: path.join(SHOTS, "10_adaptive_learning_phase3.png") });

  // 4. Knowledge Base (upload PDF + retrieval test)
  await page.getByRole("button", { name: "Knowledge Base" }).click();
  await page.locator('input[aria-label="Upload knowledge files"]').setInputFiles(path.join(ROOT, "datasets/samples/sample_company_policy.pdf"));
  await page.getByText("sample_company_policy.pdf").first().waitFor({ timeout: 15000 });
  await page.getByLabel("Retrieval question").fill("What is the probation period?");
  await page.getByRole("button", { name: "Retrieve evidence" }).click();
  await page.getByText(/90 days/i).first().waitFor({ timeout: 10000 });
  ok("knowledge_base_pdf_and_retrieve", true, { uploaded: "sample_company_policy.pdf", hit: "90 days" });
  await page.screenshot({ path: path.join(SHOTS, "04_knowledge_base.png") });

  // 5. Inference Studio checks (Text, Math, Reasoning, PDF, Missing Evidence, CSV, Image, Audio, Budget=0, Escalation)
  await runStudioPrompt(page, "studio_text_factual", "What does HTTP stand for in computer networking?", {
    providerMode: "HYBRID_FREE",
    expectSubstrings: ["hypertext transfer protocol"],
  });
  await page.screenshot({ path: path.join(SHOTS, "11_studio_calibrated_phase3.png") });
  await runStudioPrompt(page, "studio_math_deterministic", "Calculate (420 + 180) * 5.", {
    expectSubstrings: ["3,000"],
  });
  await page.screenshot({ path: path.join(SHOTS, "05_studio_math_graph.png") });

  await runStudioPrompt(page, "studio_reasoning_syllogism", "If all Rons are Rans and no Rans are Rens, can any Ron be a Ren? Explain briefly and end with yes or no.", {
    expectSubstrings: ["no"],
  });

  await runStudioPrompt(page, "studio_pdf_grounded_calc", "According to the attached company policy, compute the annual professional certification reimbursement for 10 employees.", {
    docName: "sample_company_policy.pdf",
    expectSubstrings: ["1,85,000"],
  });

  await runStudioPrompt(page, "studio_pdf_early_termination_missing_evidence", "According to the attached company policy, what is the CEO's personal yacht allowance?", {
    docName: "sample_company_policy.pdf",
    expectSubstrings: ["does not contain"],
  });

  await runStudioPrompt(page, "studio_csv_deterministic", "What is the total Sales in the attached CSV?", {
    attachFile: path.join(ROOT, "datasets/samples/sample_sales.csv"),
    expectSubstrings: ["90,000"],
  });

  await runStudioPrompt(page, "studio_vision_image", "Read all four bar values from this chart and compute their total sum.", {
    attachFile: path.join(ROOT, "datasets/samples/sample_chart.png"),
    waitMs: 50000,
    expectSubstrings: ["600"],
  });

  await runStudioPrompt(page, "studio_audio_whisper", "Transcribe the attached audio recording.", {
    providerMode: "LOCAL_ONLY",
    attachFile: path.join(ROOT, "datasets/samples/public_jfk.wav"),
    waitMs: 45000,
    expectSubstrings: ["country"],
  });
  // Switch back to HYBRID_FREE after LOCAL_ONLY audio test
  await page.getByLabel("Inference provider").selectOption("HYBRID_FREE");

  await runStudioPrompt(page, "studio_budget_max_calls_0", "Explain why DNS uses caching.", {
    maxCalls: 0,
    expectSubstrings: ["budget"],
  });

  await runStudioPrompt(page, "studio_sandbox_automatic_escalation", "Calculate 14 * 15.", {
    mode: "sandbox",
    fault: "invalid_tool_args",
    expectSubstrings: ["210"],
  });
  await page.screenshot({ path: path.join(SHOTS, "06_studio_escalation.png") });

  // 6. Execution Traces & Graphs
  await page.getByRole("button", { name: "Execution Traces" }).click();
  await page.waitForTimeout(800);
  const runsBeforeLogout = await page.evaluate(async () => (await (await fetch("/api/runs?mode=live", { credentials: "include" })).json()));
  const sandboxRuns = await page.evaluate(async () => (await (await fetch("/api/runs?mode=sandbox", { credentials: "include" })).json()));
  const traceRowCount = await page.locator("table tbody tr").count();
  const allRuns = [...(runsBeforeLogout || []), ...(sandboxRuns || [])];
  ok("execution_traces_and_backend_origin", traceRowCount >= 9 && allRuns.length >= 10, {
    ui_rows: traceRowCount,
    live_runs: (runsBeforeLogout || []).length,
    sandbox_runs: (sandboxRuns || []).length,
    unique_routes: [...new Set(allRuns.map((r) => r.plans?.at(-1)?.id || r.route))],
  });
  await page.screenshot({ path: path.join(SHOTS, "07_execution_traces.png") });

  // 7. Benchmark Arena (fresh custom dataset upload + execution)
  await page.getByRole("button", { name: "Benchmark Arena" }).click();
  await page.getByLabel("Execution mode").selectOption("live");
  await page.getByRole("button", { name: "Upload Dataset" }).click();
  await page.getByLabel("Upload benchmark dataset").setInputFiles(path.join(ROOT, "docs/results/spectov_fresh_benchmark.csv"));
  await page.getByRole("button", { name: "Save benchmark" }).click();
  await page.getByText(/Benchmark saved/i).waitFor({ timeout: 10000 });
  const dsSelect = page.getByLabel("Dataset source");
  const savedOpt = await dsSelect.locator("option", { hasText: "spectov_fresh_benchmark" }).first().getAttribute("value");
  if (savedOpt) await dsSelect.selectOption(savedOpt);
  const runBenchBtn = page.getByRole("button", { name: "Run benchmark" });
  await runBenchBtn.waitFor({ state: "visible", timeout: 10000 });
  await page.waitForFunction(() => {
    const b = [...document.querySelectorAll("button")].find((x) => x.textContent?.includes("Run benchmark"));
    return b && !b.disabled;
  }, { timeout: 10000 });
  await runBenchBtn.click();
  await page.getByText("Measured comparison").waitFor({ timeout: 90000 });
  await page.getByRole("button", { name: "Cancel benchmark" }).waitFor({ state: "hidden", timeout: 90000 }).catch(() => {});
  await page.waitForTimeout(600);
  const benchText = await page.locator("main").innerText();
  const benchApi = await page.evaluate(async () => (await (await fetch("/api/benchmarks?mode=live", { credentials: "include" })).json()));
  ok("benchmark_arena_fresh_live_run", benchText.includes("Measured comparison") && Array.isArray(benchApi) && benchApi.length >= 1, {
    benchmark_runs_saved: benchApi.length,
    latest_adaptive_acc: benchApi[0]?.summary?.adaptive?.task_success_rate,
    latest_fixed_acc: benchApi[0]?.summary?.fixed?.task_success_rate,
    latest_adaptive_mean_ms: benchApi[0]?.summary?.adaptive?.mean_latency_ms,
    latest_fixed_mean_ms: benchApi[0]?.summary?.fixed?.mean_latency_ms,
  });
  await page.screenshot({ path: path.join(SHOTS, "08_benchmark_arena.png") });

  // 8. Sign out & Re-login Persistence (Conversation history & Knowledge Base preserved)
  await page.getByRole("button", { name: "Sign out" }).click();
  await page.locator("#cr-login-email").waitFor({ timeout: 10000 });
  await page.locator("#cr-login-email").fill(email);
  await page.locator("#cr-login-password").fill(pass);
  await page.locator('button[type="submit"]').click();
  await page.getByRole("button", { name: "Overview" }).waitFor({ timeout: 15000 });
  await page.getByRole("button", { name: "Execution Traces" }).click();
  await page.waitForTimeout(600);
  const runsAfterRelogin = await page.evaluate(async () => (await (await fetch("/api/runs", { credentials: "include" })).json()));
  await page.getByRole("button", { name: "Overview" }).click();
  await page.waitForTimeout(500);
  await page.screenshot({ path: path.join(SHOTS, "09_overview_post_run.png") });
  ok("persistence_relogin_history", runsAfterRelogin.length >= runsBeforeLogout.length && runsAfterRelogin.length >= 10, {
    runs_before: runsBeforeLogout.length,
    runs_after: runsAfterRelogin.length,
  });

  report.console_errors = consoleErrors;
  fs.writeFileSync(path.join(ROOT, "docs/results/spectov_live_ui_verification.json"), JSON.stringify(report, null, 2) + "\n");
  await browser.close();

  console.log(`\nSUMMARY: ${report.checks.filter((c) => c.passed).length}/${report.checks.length} passed, consoleErrors=${consoleErrors.length}`);
  if (report.failures.length) {
    console.log("FAILURES:", JSON.stringify(report.failures, null, 2));
    process.exit(1);
  }
})();
