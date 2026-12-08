// @vitest-environment jsdom
import React from "react";
import { render, screen, fireEvent, waitFor, cleanup } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { describe, it, expect, vi, afterEach, beforeEach } from "vitest";
vi.mock("@xyflow/react", () => ({
  ReactFlow: ({ children }: any) => <div data-testid="graph">{children}</div>,
  Background: () => null,
  Controls: () => null,
  MarkerType: { ArrowClosed: "arrow" },
}));
vi.mock("recharts", () => ({
  ResponsiveContainer: ({ children }: any) => <div>{children}</div>,
  AreaChart: () => null, Area: () => null, CartesianGrid: () => null, XAxis: () => null, YAxis: () => null,
  Tooltip: () => null, BarChart: () => null, Bar: () => null, Legend: () => null,
  LineChart: () => null, Line: () => null, PieChart: () => null, Pie: () => null, Cell: () => null,
}));
vi.mock("react-dom/client", () => ({ createRoot: () => ({ render: () => null }) }));
import { App } from "./main";

const SETTINGS = { threshold: 0.85, profile: "auto", model_calls: 6, seconds: 60, escalations: 2, max_cost: null, mode: "live", policy: "validated", adaptive_learning: true, retention_days: 30 };
const REGISTRY = [{ id: "calculator", name: "Calculator", kind: "tool", provider: "Local deterministic tool", available: true, enabled: true, operations: ["arithmetic"], modalities: ["text"], health: { functional_test: true } }];
function base(url: string): unknown {
  if (url.includes("learning/status")) return { mode: "live", state: "NOT FITTED", active: null, candidate: null };
  if (url.includes("intent-model")) return { loaded: true, algorithm: "TF-IDF + LR", heldout: { accuracy: 0.78, macro_f1: 0.72 }, training_samples: 1386, evaluation_samples: 257 };
  if (url.includes("providers/status")) return { key_configured: false, models: [], shared_models: {} };
  if (url.includes("benchmark-datasets")) return { datasets: [{ id: "smoke_v3", name: "Smoke test (8 cases)", categories: ["arithmetic"] }], baselines: ["fixed_medium"] };
  if (url.includes("metrics")) return { attempted: 0, successful: 0, failed: 0, verified: 0, tokens: 0 };
  if (url.includes("settings")) return SETTINGS;
  if (url.includes("registry")) return REGISTRY;
  return [];
}
const mockedFetch = vi.fn();
const resp = (body: unknown) => ({ ok: true, headers: { get: () => "application/json" }, json: async () => body, text: async () => JSON.stringify(body) });
beforeEach(() => {
  globalThis.fetch = mockedFetch;
  mockedFetch.mockImplementation(async (url: string) => resp(base(url)));
});
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});
function mount() {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <App />
    </QueryClientProvider>,
  );
}
function sse(events: object[]) {
  const enc = new TextEncoder();
  const chunks = events.map((e) => enc.encode("data: " + JSON.stringify(e) + "\n\n"));
  let i = 0;
  return { ok: true, body: { getReader: () => ({ read: async () => (i < chunks.length ? { done: false, value: chunks[i++] } : { done: true, value: undefined }) }) } };
}
describe("workspace", () => {
  it("removes the workspace identity block and currency date without changing navigation", () => {
    const {container}=mount();
    expect(screen.queryByText("Personal workspace")).toBeNull();
    expect(container.querySelector(".workspace")).toBeNull();
    expect(container.querySelector(".currency-selector small")).toBeNull();
    expect(screen.getByLabelText("Display currency")).toBeTruthy();
    expect(screen.getByText("Model Registry")).toBeTruthy();
  });
  it("retains sequential learning actions and hides training export buttons", async () => {
    mount();
    fireEvent.click(screen.getByText("Adaptive Learning"));
    await screen.findAllByText("78.00%");
    expect(screen.getByText("0.7200")).toBeTruthy();
    for(const name of ["Collect Observations","Train Routing Policy","Evaluate Policy","Activate Validated Policy","Calibrate Confidence"])
      expect(screen.getByRole("button",{name})).toBeTruthy();
    expect(screen.queryByRole("button",{name:/Export training results/i})).toBeNull();
  });

  it("navigates to studio and populates a usable example", () => {
    mount();
    fireEvent.click(screen.getByText("New inference"));
    fireEvent.click(screen.getByText("Safe calculation"));
    expect((screen.getByLabelText("What would you like to solve?") as HTMLTextAreaElement).value).toBe("Calculate 12*13");
    expect(screen.getByTestId("graph")).toBeTruthy();
  });
  it("keeps benchmark results empty before a real run", async () => {
    mount();
    fireEvent.click(screen.getByText("Benchmark Arena"));
    expect(screen.getByText("Evidence starts with a run")).toBeTruthy();
    expect(screen.getByText("Run benchmark")).toBeTruthy();
  });
  it("changes execution mode explicitly", () => {
    mount();
    fireEvent.change(screen.getByLabelText("Execution mode"), { target: { value: "sandbox" } });
    expect(screen.getByText(/Sandbox mode · Deterministic fixtures/)).toBeTruthy();
  });
  it("changes the theme", async () => {
    mount();
    fireEvent.click(screen.getByText("Settings", { selector: "nav button" }));
    await waitFor(() => screen.getByText("Light", { selector: "button" }));
    fireEvent.click(screen.getByText("Light", { selector: "button" }));
    await waitFor(() => expect(document.documentElement.dataset.theme).toBe("light"));
  });
  it("uploads files through the working API", async () => {
    mount();
    fireEvent.click(screen.getByText("Knowledge Base"));
    const file = new File(["sample evidence"], "sample.txt", { type: "text/plain" });
    mockedFetch.mockImplementation(async (url: string) => resp(url.includes("uploads") ? { kind: "document", id: "d1", name: "sample.txt" } : base(url)));
    fireEvent.change(screen.getByLabelText("Upload knowledge files"), { target: { files: [file] } });
    await waitFor(() => expect(mockedFetch.mock.calls.some(([url, opts]) => url === "/api/uploads" && opts.body instanceof FormData)).toBe(true));
  });
  it("validates settings before running", async () => {
    mount();
    fireEvent.click(screen.getByText("New inference"));
    fireEvent.change(screen.getByLabelText("What would you like to solve?"), { target: { value: "Calculate 2+2" } });
    fireEvent.change(screen.getByText("Max model calls").querySelector("input")!, { target: { value: "99" } });
    fireEvent.click(screen.getByText("Run inference"));
    await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("Max model calls must be 0–20"));
  });
  it("ignores late events from a different request and shows the current answer", async () => {
    mount();
    fireEvent.click(screen.getByText("New inference"));
    fireEvent.change(screen.getByLabelText("What would you like to solve?"), { target: { value: "Convert 5 km to m" } });
    mockedFetch.mockImplementation(async (url: string, opts?: any) => {
      if (url === "/api/runs" && opts?.method === "POST") return resp({ id: "new-run" });
      if (url.includes("/events"))
        return sse([
          { event: "done", request_id: "old-run", trace: { id: "old-run", status: "uncertain", answer: "No final answer. Provide principal, annual rate, and years as numbers." } },
          { event: "done", request_id: "new-run", trace: { id: "new-run", status: "completed", answer: "5 km = 5,000 m", plans: [] } },
        ]);
      return resp(base(url));
    });
    fireEvent.click(screen.getByText("Run inference"));
    await waitFor(() => expect(screen.getByText("5 km = 5,000 m")).toBeTruthy());
    expect(screen.queryByText(/Provide principal/)).toBeNull();
  });
});

it("shows a clear unfitted routing-policy state and the trained classifier", async () => {
  mount();
  fireEvent.click(screen.getByText("Adaptive Learning", { selector: "nav button" }));
  await waitFor(() => expect(screen.getAllByText("Pending").length).toBeGreaterThan(0));
  await waitFor(() => expect(screen.getByText("Loaded")).toBeTruthy());
});

describe('minimal benchmark editor',()=>{
 it('shows only question and answer fields for a manually created benchmark',async()=>{
  mount();fireEvent.click(screen.getByText('Benchmark Arena',{selector:'nav button'}));
  await waitFor(()=>screen.getByLabelText('Dataset source'));
  fireEvent.change(screen.getByLabelText('Dataset source'),{target:{value:'__manual'}});
  expect(screen.getByLabelText('Dataset name')).toBeTruthy();expect(screen.getByLabelText('Question')).toBeTruthy();expect(screen.getByLabelText('Expected answer')).toBeTruthy();
  for(const name of ['Expected complexity','Numeric tolerance','Required capabilities','Category','Search test cases'])expect(screen.queryByLabelText(name)).toBeNull();
  expect(screen.queryByText('CSV template')).toBeNull();expect(screen.getByText('Save benchmark')).toBeTruthy();
 });
 it('keeps template downloads inside the upload dialog',async()=>{
  mount();fireEvent.click(screen.getByText('Benchmark Arena',{selector:'nav button'}));
  await waitFor(()=>screen.getByText('Upload Dataset'));fireEvent.click(screen.getByText('Upload Dataset'));
  expect(screen.getByRole('dialog',{name:'Upload custom dataset'})).toBeTruthy();expect(screen.getByText('CSV template')).toBeTruthy();
  fireEvent.click(screen.getByText('Close',{selector:'button'}));expect(screen.queryByText('CSV template')).toBeNull();
 });
});
