import { OfflineCandidateReport } from "./OfflineCandidateReport";
import { HistoricalPerformance } from "./HistoricalPerformance";
import { expectedAnswer } from "./expectedAnswer";
import { normalExecutions, ExecutionStageGraph, BenchmarkLatencyGraph, SavedExecutionGraph } from "./ExecutionGraphs";
import { useLearningMonitoring } from "./useLearningMonitoring";
import { LearningControls } from "./LearningControls";
import { LearningModelCards } from "./LearningModelCards";
import { AuthGate, AuthProvider, type AuthUser } from "./auth";
import React, { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  QueryClient,
  QueryClientProvider,
  useQuery,
} from "@tanstack/react-query";
import { ReactFlow, Background, Controls, MarkerType } from "@xyflow/react";
import { ResponseCharts } from "./ResponseCharts";
import {
  Activity,
  Network,
  LayoutDashboard,
  Workflow,
  FlaskConical,
  Database,
  Boxes,
  BrainCircuit,
  Settings,
  Play,
  Square,
  Upload,
  Check,
  ChevronRight,
  Clock,
  Coins,
  ShieldCheck,
  Zap,
  Sun,
  Moon,
  Download,
  Copy,
  Plus,
  Search,
  Menu,
  X,
  ExternalLink,
  BookOpen,
  Layers,
  AlertCircle,
  Trash2,
  Calculator,
  RefreshCw,
  FileText,
  Info,
} from "lucide-react";
import { api, download, money, ms, pct, newRequestId } from "./api";
import "@xyflow/react/dist/style.css";
import "./style.css";
import { Response, verificationLabel } from "./Response";
import { CurrencySelector, BudgetInput, useCurrency } from "./CurrencyControls";
import { withCurrencyReport } from "./currencyStore";
import { LearningEvaluation } from "./LearningEvaluation";
import { DocumentLibrary } from "./DocumentLibrary";
import { ActivityHistory } from "./ActivityHistory";
import { Feedback } from "./Feedback";
import { UsageTable } from "./UsageTable";
import { removedImageCase } from './benchmarkEligibility';
import { DatasetManager } from "./DatasetManager";
import { RouteIntelligence, graphHistory, humanLabel } from "./RouteIntelligence";
type Data = Record<string, any>;
const pages = [
  ["Overview", LayoutDashboard],
  ["Inference Studio", Workflow],
  ["Execution Traces", Activity],
  ["Benchmark Arena", FlaskConical],
  ["Model Registry", Boxes],
  ["Knowledge Base", Database],
  ["Adaptive Learning", BrainCircuit],
  ["Settings", Settings],
] as const;
const queryClient = new QueryClient();
function Tag({
  children,
  tone = "blue",
}: {
  children: React.ReactNode;
  tone?: string;
}) {
  return <span className={"tag " + tone}>{children}</span>;
}
function Empty({ title, detail }: { title: string; detail: string }) {
  return (
    <div className="empty">
      <Network size={30} />
      <h3>{title}</h3>
      <p>{detail}</p>
    </div>
  );
}
const examples: [string, string][] = [
  ["Factual recall", "What is the capital of Japan?"],
  ["Compound interest", "Calculate the compound interest on ₹50,000 at an annual interest rate of 8% for five years, compounded annually."],
  ["Safe calculation", "Calculate 12*13"],
  ["Server failure probability", "Three independent servers each have a 10% probability of failure. Calculate the probability that at least two servers fail. Explain each step and verify the result."],
  ["Unit conversion", "Convert 5 km to m"],
  ["Multi-tool", "Convert 72 km/h to m/s and calculate seven squared plus three cubed"],
  ["Document + calculator", "According to the company policy, calculate the total annual certification reimbursement for 37 employees. Cite the source and verify the calculation."],
  ["Missing evidence", "According to the company policy, what is the CEO's name?"],
  ["Complex reasoning", "A cloud-hosted application experiences increasing latency despite decreasing network traffic. Analyze possible causes, distinguish symptoms from underlying causes, propose diagnostic steps and explain the limitations of the available evidence."],
];
const TIPS: Record<string, string> = {
  profile: "Auto balances quality, latency, cost and reliability. Economy prefers local tools and cheap models. Speed prefers low measured latency. Accuracy prefers verified routes. Custom uses your weights. Hard capability, budget and safety constraints always win.",
  calls: "Maximum provider attempts for this request, retries included. 0 allows local-tool-only routes.",
  deadline: "Wall-clock limit. No new operation starts after it; an in-flight provider request may still finish on the provider side.",
  cost: "Optional USD cap. Blank means no user-specified cap (not $0). A cap is enforced only for models with a sourced price.",
  threshold: "Required confidence for tasks that need verification (deterministic, document or high-risk). Never inflated to pass.",
  escalations: "Maximum re-plans after a classified failure. Each escalation changes the execution pathway.",
};
const STATUS_TONE: Record<string, string> = { completed: "green", running: "cyan", failed: "amber", error: "amber", skipped: "neutral", cancelled: "neutral", pending: "neutral" };
function componentLabel(name: string) {
  return ({ light: "Light Language Model", medium: "Medium Language Model", advanced: "Advanced Language Model", calculator: "Calculator", conversion: "Unit Converter", retriever: "Document Retriever", vision: "Image Analysis", audio: "Audio Analysis", "deterministic-verifier": "Deterministic Verification", verifier: "Model Verification", composer: "Final Response", csv: "CSV Analysis" } as Record<string, string>)[name] || name?.replaceAll("_", " ");
}
function nodeIcon(n: Data) {
  if (n.operation === "compose" || n.operation === "clarify") return <FileText size={17} />;
  if (n.operation?.startsWith("verify")) return <ShieldCheck size={17} />;
  if (n.component === "retriever") return <Database size={17} />;
  if (n.component === "calculator" || n.component === "conversion" || n.component === "csv" || n.component === "metadata") return <Calculator size={17} />;
  return <BrainCircuit size={17} />;
}
function Graph({ plan, onNode }: { plan: Data | null; onNode?: (n: Data) => void }) {
  const nodes: Data[] = plan?.nodes || [];
  const depths: Record<string, number> = {};
  let pending = [...nodes];
  for (let i = 0; i < nodes.length && pending.length; i++) {
    const ready = pending.filter((n) => n.dependencies.every((d: string) => d in depths));
    for (const n of ready) depths[n.id] = n.dependencies.length ? Math.max(...n.dependencies.map((d: string) => depths[d])) + 1 : 0;
    pending = pending.filter((n) => !ready.includes(n));
  }
  const count: Record<number, number> = {};
  for (const n of nodes) count[depths[n.id] || 0] = (count[depths[n.id] || 0] || 0) + 1;
  const lanes: Record<number, number> = {};
  const maxDepth = Math.max(0, ...Object.values(depths));
  const COLS = maxDepth >= 4 ? 3 : maxDepth + 1;
  const maxLanes = Math.max(1, ...Object.values(count));
  const flowNodes = nodes.map((n: Data) => {
    const d = depths[n.id] || 0;
    const lane = lanes[d] || 0;
    lanes[d] = lane + 1;
    const status = n.status === "failed" ? "error" : n.status;
    return {
      id: n.id,
      // Wrap long chains into rows of COLS columns (boustrophedon) so fit-to-view keeps labels readable.
      position: (() => {
        const row = Math.floor(d / COLS), col = d % COLS;
        const x = (row % 2 === 0 ? col : COLS - 1 - col) * 270;
        return { x, y: row * (maxLanes * 155 + 70) + lane * 155 - ((count[d] || 1) - 1) * 60 + ((maxLanes - 1) * 60) };
      })(),
      data: {
        label: (
          <div className={"graphnode " + status} title={`${n.component} · ${n.operation}${n.model ? " · " + n.model : ""}`}>
            <span className="nodeicon">{nodeIcon(n)}</span>
            <div>
              <small>{n.attempt ? `Attempt ${n.attempt} · ` : ""}{n.operation === "compose" ? "Final Response" : humanLabel(n.operation)}</small>
              <strong>{n.operation === "parse" ? "Request Parsing" : n.params?.logical_capability ? humanLabel(n.params.logical_capability) : n.operation === "verify_evidence" ? "Citation Checks" : componentLabel(n.component)}</strong>
              <em>
                {n.status === "pending" ? "Awaiting execution" : n.status === "running" ? "Processing…" : n.status === "skipped" ? "Skipped" : n.status === "cancelled" ? "Cancelled" : n.status === "failed" ? "Failed · " + ms(n.duration_ms) : "Completed · " + ms(n.duration_ms)}
              </em>
            </div>
            <span className={"nodestatus " + status} />
          </div>
        ),
      },
      style: { width: 230, padding: 0, border: 0, background: "transparent" },
    };
  });
  const edges = nodes.flatMap((n: Data) =>
    n.dependencies.map((d: string) => ({
      id: d + "-" + n.id,
      source: d,
      target: n.id,
      animated: n.status === "running",
      style: { stroke: n.status === "completed" ? "#3b82f6" : n.status === "failed" ? "#f59e0b" : "#4a5d7e", strokeWidth: 1.8 },
      markerEnd: { type: MarkerType.ArrowClosed, color: "#6b84ad" },
    })),
  );
  for (const [i, edge] of (plan?.escalationEdges || []).entries()) {
    edges.push({id: `escalation-${i}`, ...edge, animated: false, style: {stroke: '#f59e0b', strokeWidth: 2, strokeDasharray: '6 4'}, markerEnd: {type: MarkerType.ArrowClosed, color: '#f59e0b'}});
  }
  return (
    <ReactFlow
      key={(plan?.id || "empty") + ":" + nodes.map(n => n.id).join(",")}
      nodes={flowNodes}
      edges={edges}
      fitView
      fitViewOptions={{ padding: 0.24, maxZoom: 1.05 }}
      minZoom={0.2}
      maxZoom={1.8}
      nodesDraggable={false}
      onNodeClick={(_, n) => onNode?.(nodes.find((x: Data) => x.id === n.id)!)}
    >
      <Background color="#27344c" gap={22} />
      <Controls showInteractive={false} />
      {!nodes.length && (
        <div className="graph-empty">
          <Network size={40} />
          <strong>Your next request has its own architecture.</strong>
          <span>Run inference to generate a capability-aware execution graph.</span>
        </div>
      )}
    </ReactFlow>
  );
}
interface AppAuthProps { authUser?: AuthUser | null; onSignOut?: () => Promise<void>; onConnectGoogle?: () => void; }
function App({ authUser, onSignOut, onConnectGoogle }:AppAuthProps = {}) {
  const conversationKey=`cr-conversation:${authUser?.id||'local'}`;
  const [conversationIds,setConversationIds]=useState<Record<string,string>>(()=>{
    try{return JSON.parse(localStorage.getItem(conversationKey)||'{}');}catch{return {};}
  });
  const [page, setPage] = useState("Overview"),
    [mode, setMode] = useState(authUser?.is_guest ? "sandbox" : "live"),
    [mobile, setMobile] = useState(false),
    [theme, setTheme] = useState(authUser ? "dark" : localStorage.getItem("nr-theme") || "dark"),
    [error, setError] = useState(""),
    [notice, setNotice] = useState("");
  const [prompt, setPrompt] = useState(""),
    [profile, setProfile] = useState("auto"),
    [maxCalls, setMaxCalls] = useState(6),
    [seconds, setSeconds] = useState(60),
    [maxCost, setMaxCost] = useState(""),
    [threshold, setThreshold] = useState(0.95),
    [escalations, setEscalations] = useState(2),
    [fault, setFault] = useState(""),
    [weights, setWeights] = useState<Record<string, number>>({ quality: 0.55, cost: 0.15, latency: 0.15, risk: 0.15 });
  const [attachments, setAttachments] = useState<Data[]>([]),
    [selectedDocs, setSelectedDocs] = useState<string[]>([]),
    [running, setRunning] = useState(false),
    [run, setRun] = useState<Data | null>(null),
    [plan, setPlan] = useState<Data | null>(null),
    [node, setNode] = useState<Data | null>(null),
    [alternatives, setAlternatives] = useState<Data[]>([]),
    [benchmark, setBenchmark] = useState<Data | null>(null),
    [benchRow, setBenchRow] = useState<Data | null>(null),
    [bench, setBench] = useState({ dataset: "smoke_v3", count: "", baseline: "fixed_medium", categories: [] as string[], threshold: .85, maxSeconds:300, maxCostUsd:"" }),
    [estimate, setEstimate] = useState<Data | null>(null),
    [datasetDirty,setDatasetDirty] = useState(false),
    [filter, setFilter] = useState(""),
    [retrieveQuery, setRetrieveQuery] = useState(""),
    [hits, setHits] = useState<Data[] | null>(null),
    [traceFilter, setTraceFilter] = useState("all"),
    [statusFilter, setStatusFilter] = useState("all"),
    [uploading, setUploading] = useState(false),
    [settingsDraft, setSettingsDraft] = useState<Data | null>(null),
    [confirmPurge, setConfirmPurge] = useState(false),
    [confirmReset, setConfirmReset] = useState(false);
  const [memoryCap,setMemoryCap]=useState("");
  const [providerMode,setProviderMode]=useState(()=>localStorage.getItem('nr-provider-mode') || 'HYBRID_FREE');
  useEffect(()=>localStorage.setItem('nr-provider-mode',providerMode),[providerMode]);
  useEffect(()=>{api('/providers/mode').then(value=>{if(value?.provider_mode)setProviderMode(value.provider_mode);}).catch(()=>{});},[]);
  const currency = useCurrency();
  const activeRequest = useRef<string | null>(null);
  const settingsLoaded = useRef(false);
  const pageMain=useRef<HTMLElement>(null);
  useEffect(()=>{const e=pageMain.current;if(e){e.scrollTop=0;e.scrollLeft=0;}},[page]);
  const streamAbort = useRef<AbortController | null>(null);
  useEffect(()=>()=>streamAbort.current?.abort(),[]);
  const registry = useQuery({ queryKey: ["registry", mode, providerMode], queryFn: () => api("/registry?mode=" + mode + "&provider_mode=" + providerMode), refetchInterval: 30000 });
  const traces = useQuery({ queryKey: ["traces", mode], queryFn: () => api("/runs?mode=" + mode), refetchInterval: running ? 3000 : 5000 });
  const metricsQ = useQuery({ queryKey: ["metrics", mode], queryFn: () => api("/metrics?mode=" + mode), refetchInterval: 15000 });
  const docs = useQuery({ queryKey: ["documents"], queryFn: () => api("/documents") });
  const learning = useQuery({ queryKey: ["learning", mode], queryFn: () => api("/learning?mode=" + mode), refetchInterval: 20000 });
  const learnStatus = useQuery({ queryKey: ["learn-status", mode, providerMode], queryFn: () => api("/learning/status?mode=" + mode + "&provider_mode=" + providerMode), refetchInterval: page === "Adaptive Learning" ? false : 5000 });
  const intentModel = useQuery({ queryKey: ["intent-model"], queryFn: () => api("/intent-model") });
  const learningMonitor = useLearningMonitoring(mode,providerMode,page === "Adaptive Learning");
  const providerStatus = useQuery({ queryKey: ["provider-status"], queryFn: () => api("/providers/status") });
  const settings = useQuery({ queryKey: ["settings"], queryFn: () => api("/settings") });
  const benchmarks = useQuery({ queryKey: ["benchmarks", mode], queryFn: () => api("/benchmarks?mode=" + mode), refetchInterval: ["Overview","Benchmark Arena"].includes(page) ? 5000 : false });
  const benchSets = useQuery({ queryKey: ["benchmark-datasets"], queryFn: () => api("/benchmark-datasets") });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("nr-theme", theme);
  }, [theme]);
  useEffect(() => {
    const s = settings.data;
    if (s && typeof s === "object") {
      if (typeof s.threshold === "number") setThreshold(s.threshold);
      if (s.profile) setProfile(s.profile);
      if (typeof s.model_calls === "number") setMaxCalls(s.model_calls);
      if (typeof s.seconds === "number") setSeconds(s.seconds);
      if (typeof s.escalations === "number") setEscalations(s.escalations);
      setMaxCost(s.max_cost == null ? "" : String(s.max_cost));
      setMemoryCap(s.memory_mb==null ? "" : String(s.memory_mb));
      setSettingsDraft(s);
      if (!settingsLoaded.current && (s.mode === "live" || s.mode === "sandbox")) setMode(authUser?.is_guest ? "sandbox" : s.mode);
      if(authUser && !settingsLoaded.current && (s.theme === "dark" || s.theme === "light"))setTheme(s.theme);
      settingsLoaded.current = true;
    }
  }, [settings.data]);
  useEffect(() => {
    if (!benchmark || benchmark.status !== "running") return;
    const timer = setInterval(
      () =>
        api("/benchmarks/" + benchmark.id)
          .then((b) => {
            setBenchmark(b);
            if (b.status !== "running") benchmarks.refetch();
          })
          .catch((e) => setError(e.message)),
      700,
    );
    return () => clearInterval(timer);
  }, [benchmark?.id, benchmark?.status]);
  useEffect(() => {
    if (notice) {
      const t = setTimeout(() => setNotice(""), 4000);
      return () => clearTimeout(t);
    }
  }, [notice]);
  useEffect(()=>setEstimate(null),[bench.dataset,bench.count,bench.baseline,bench.categories,bench.threshold,bench.maxSeconds,bench.maxCostUsd,profile,mode,providerMode]);
  function updateTheme(next:string) { setTheme(next);if(authUser)void api("/settings",{theme:next},"PATCH").catch(()=>{}); }
  function nav(p: string) {
    setPage(p);
    setMobile(false);
    setError("");
    setFilter("");
  }
  async function act(fn: () => Promise<any>) {
    setError("");
    try {
      return await fn();
    } catch (e) {
      setError((e as Error).message);
    }
  }
  async function upload(files: FileList | null) {
    if (!files) return;
    setUploading(true);
    await act(async () => {
      for (const file of Array.from(files)) {
        if(file.type.startsWith("image/")||/\.(png|jpe?g|webp|gif|bmp|tiff?|heic|avif)$/i.test(file.name))throw new Error("Image uploads and image inference have been removed.");
        const f = new FormData();f.append("file",file);
        const a = await api("/uploads", f);
        if(a.kind==="document"){setSelectedDocs(v=>Array.from(new Set([...v,a.id])));await docs.refetch();}
        else setAttachments(v=>[...v,a]);
      }
      setNotice("Files processed successfully");
    });
    setUploading(false);
  }
  function validate(requestPrompt=prompt): string | null {
    if (!requestPrompt.trim()) return "Enter a request.";
    if (requestPrompt.length > 16000) return "Request exceeds 16,000 characters.";
    if (!(maxCalls >= 0 && maxCalls <= 20)) return "Max model calls must be 0–20.";
    if (!(seconds >= 1 && seconds <= 300)) return "Deadline must be 1–300 seconds.";
    if (maxCost !== "" && !(Number(maxCost) >= 0 && Number(maxCost) <= 100)) return "Maximum API cost must be blank or 0–100 USD.";
    if (profile === "custom" && Object.values(weights).reduce((a, b) => a + b, 0) <= 0) return "Custom weights need a positive total.";
    return null;
  }
  async function start(candidate?: string, stayInKnowledge=false) {
    if(uploading)return setError("Wait for attachment registration before running inference.");
    const conversationId=conversationIds[mode]||newRequestId();
    if(!conversationIds[mode]){
      const next={...conversationIds,[mode]:conversationId};setConversationIds(next);localStorage.setItem(conversationKey,JSON.stringify(next));
    }
    const historyRows=[...(traces.data||[])].reverse().filter((t:Data)=>t.conversation_id===conversationId && !t.baseline && !['queued','running','starting'].includes(t.status));
    if(run?.id && run.conversation_id===conversationId && !historyRows.some((t:Data)=>t.id===run.id))historyRows.push(run);
    const history=historyRows.flatMap((t:Data)=>[{role:'user',content:t.prompt||''},{role:'assistant',content:t.answer||''}]).filter(t=>t.content).slice(-40);
    const requestPrompt=prompt;
    const invalid = validate(requestPrompt);
    if (invalid) return setError(invalid);
    streamAbort.current?.abort();
    const controller = new AbortController();
    streamAbort.current = controller;
    const clientId = newRequestId();
    activeRequest.current = clientId;
    setError("");
    setRunning(true);
    setRun({ status: "starting", answer: "", prompt, document_ids:selectedDocs, client_request_id: clientId });
    setPlan(null);
    setAlternatives([]);
    setNode(null);
    setPage(stayInKnowledge?"Knowledge Base":"Inference Studio");
    let serverId = "";
    try {
      if(providerMode==='LOCAL_ONLY')await api('/providers/mode');
      const r = await api("/runs", {
        prompt:requestPrompt, conversation_id:conversationId, history, mode, provider_mode:providerMode, profile, threshold, client_request_id: clientId, fault: mode === "sandbox" && fault ? fault : null,
        document_ids: selectedDocs, attachment_ids: attachments.map((a) => a.id), candidate, weights,
        budget: { memory_mb:memoryCap===""?null:Number(memoryCap), model_calls: maxCalls, seconds, escalations, max_cost: maxCost === "" ? null : Number(maxCost) },
      }, undefined, controller.signal);
      serverId = r.id;
      if (activeRequest.current !== clientId) return;
      setRun({ id: r.id, client_request_id: clientId, status: "running", answer: "", prompt });
      const response = await fetch("/api/runs/" + r.id + "/events", {
        signal: controller.signal,
        credentials: "include",
        headers: sessionStorage.getItem("nr-token") ? { "X-API-Key": sessionStorage.getItem("nr-token")! } : {},
      });
      if (!response.ok || !response.body) throw new Error("Could not connect to execution events");
      const reader = response.body.getReader(),
        decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";
        for (const frame of frames) {
          if (!frame.startsWith("data: ")) continue;
          const ev = JSON.parse(frame.slice(6));
          // Ignore any late event that does not belong to the current request.
          if (ev.request_id !== serverId || activeRequest.current !== clientId) continue;
          setRun(r=>r?.id===serverId?{...r,events:[...(r.events||[]),ev]}:r);
          if (ev.event === "plan") {
            setPlan(ev.plan);
            setAlternatives(ev.alternatives || []);
          } else if (ev.event === "node_started" || ev.event === "node_finished")
            setPlan((p) => (p ? { ...p, nodes: p.nodes.map((n: Data) => (n.id === ev.node.id ? { ...n, ...ev.node } : n)) } : p));
          else if (ev.event === "analysis") setRun((r) => (r && r.id === serverId ? { ...r, analysis: ev.analysis } : r));
          else if (ev.event === "escalation") setRun((r) => (r && r.id === serverId ? { ...r, escalations: ev.attempt, lastEscalation: ev } : r));
          else if (ev.event === "done") {
            setRun(r=>({...ev.trace,events:r?.events||[]}));
            void traces.refetch();
            if (ev.trace.plans?.length) setPlan(ev.trace.plans.at(-1));
            setError("");
          }
        }
      }
    } catch (e) {
      if ((e as Error).name !== "AbortError" && activeRequest.current === clientId) setError((e as Error).message);
    } finally {
      if (activeRequest.current === clientId) {
        setRunning(false);
        traces.refetch();
        metricsQ.refetch();
        learning.refetch();
        registry.refetch();
      }
    }
  }
  const data: Data[] = traces.data || [],
    components: Data[] = Array.isArray(registry.data) ? registry.data : [],
    available = components.filter((c) => c.available),
    m: Data = metricsQ.data || {};
  const stats = [
    { label: "Attempted requests", value: String(m.attempted ?? 0), icon: Activity, sub: `${m.successful ?? 0} completed · ${m.failed ?? 0} failed · ${m.verified ?? 0} verified` },
    { label: "Successful latency", value: ms(m.successful_median_latency_ms), icon: Clock, sub: `Median of completed runs · all attempts ${ms(m.median_latency_ms)}` },
    { label: "Observed token usage", value: (m.tokens ?? 0).toLocaleString(), icon: Layers, sub: "Reported by the model provider" },
    { label: "Estimated API cost", value: m.attempted ? (m.cost_complete ? money(m.estimated_cost_usd) : money(null, m.known_cost_usd ? "partial" : "")) : "—", icon: Coins, sub: m.cost_complete ? "List price from provider-reported tokens" : m.known_cost_usd ? `≥ ${money(m.known_cost_usd)} known; some runs unpriced` : "Sourced pricing required" },
  ];
  function metricCards() {
    return (
      <div className="metrics">
        {stats.map((s) => (
          <div className="metric" key={s.label}>
            <div>
              <span>{s.label}</span>
              <s.icon size={16} />
            </div>
            <strong>{s.value}</strong>
            <small>{s.sub}</small>
          </div>
        ))}
      </div>
    );
  }
  function openTrace(t: Data) {
    if(t.conversation_id){const next={...conversationIds,[mode]:t.conversation_id};setConversationIds(next);localStorage.setItem(conversationKey,JSON.stringify(next));}
    activeRequest.current = null;
    streamAbort.current?.abort();
    setRunning(false);
    setRun(t);
    setPlan(t.plans?.at(-1) || null);
    setAlternatives(t.alternatives || []);
    setNode(null);
    setPage("Inference Studio");
  }
  function traceTable(rows: Data[]) {
    return rows.length ? (
      <div className="table-wrap trace-history" tabIndex={0} aria-label="Execution history">
        <table>
          <thead>
            <tr>
              <th>Request</th>
              <th>Intent / complexity</th>
              <th>Route</th>
              <th>Calls (model/tool)</th>
              <th>Latency</th>
              <th>Estimated API cost</th>
              <th>Status</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {rows.map((t) => (
              <tr key={t.id} onClick={() => openTrace(t)} tabIndex={0} onKeyDown={(e) => e.key === "Enter" && openTrace(t)}>
                <td>
                  <strong>{t.prompt}</strong>
                  <small>
                    {t.id.slice(0, 12)} {t.legacy && <Tag tone="neutral">LEGACY v0.2</Tag>} {t.baseline && <Tag tone="purple">BASELINE</Tag>}
                  </small>
                </td>
                <td>
                  <Tag tone={t.analysis?.complexity === "simple" ? "green" : "purple"}>{t.analysis?.intent || t.analysis?.category || "unclassified"}</Tag>
                  <small>{t.analysis?.complexity || t.analysis?.category}</small>
                </td>
                <td>{t.plans?.at(-1)?.id || "—"}</td>
                <td className="mono">
                  {t.provider_attempts ?? t.model_calls ?? 0} / {t.tool_calls ?? 0}
                </td>
                <td className="mono">{ms(t.duration_ms)}</td>
                <td className="cost-value">{money(t.cost,t.cost_status)}</td>
                <td>
                  <span className={"status " + (t.status === "completed" ? "green" : "amber")}>{t.status}</span>
                </td>
                <td>
                  <ChevronRight size={16} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    ) : (
      <Empty title="No executions yet" detail="Your actual requests, routing decisions, and measured performance will appear here." />
    );
  }
  const verificationTone = (s?: string) => (s && ["deterministically_verified", "evidence_supported", "model_verified", "calibrated"].includes(s) ? "green" : s === "heuristic" ? "amber" : "neutral");
  const lstat: Data = learnStatus.data || {};
  return (
    <div className={"app " + (["Inference Studio","Benchmark Arena"].includes(page) ? "fixed-dashboard " : "") + (page === "Inference Studio" ? "studio-page" : page === "Benchmark Arena" ? "benchmark-page" : "")}>
      <aside className={"sidebar " + (mobile ? "open" : "")}>
        <button
          className="brand"
          onClick={() => nav("Welcome")}
          aria-label="CognixRoute home"
        >
          <div className="brandmark">
            <img src="/cognixroute-mark.svg" width="28" height="28" alt="" />
          </div>
          <span>
            Cognix<span className="brandthin">Route</span>
            <small>Cognitive Intelligence and Execution</small>
          </span>
        </button>
        <div className="nav-label">WORKSPACE</div>
        <nav>
          {pages.map(([name, Icon]) => (
            <button
              key={name}
              className={page === name ? "active" : ""}
              onClick={() => nav(name)}
            >
              <Icon size={18} />
              {name}
              {name === "Inference Studio" && <kbd>⌘ K</kbd>}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="system-card">
            <span
              className={"health-dot " + (registry.isError ? "error" : "")}
            />
            <strong>
              {registry.isError ? "API unavailable" : "Local engine"}
            </strong>
            <small>
              {available.length} / {components.length} components available
            </small>
            <div className="health-bars">
              {Array.from({ length: 20 }, (_, i) => (
                <i
                  key={i}
                  style={{ opacity: i < available.length * 2 ? 1 : 0.18 }}
                />
              ))}
            </div>
          </div>
          <button onClick={() => nav("Documentation")}>
            <BookOpen size={17} />
            Documentation
            <ExternalLink size={13} />
          </button>
          <div className="profile">
            <span>{authUser ? authUser.full_name.split(/\s+/).map(w=>w[0]).join("").slice(0,2).toUpperCase() : "CR"}</span>
            <div className="cr-profile-identity">{authUser?.full_name || "CognixRoute Studio"}<small>{authUser?.email || "Version 0.3.0 · Local"}</small></div>
            <div className="cr-sidebar-auth-actions">
            {authUser && onSignOut && <button className="cr-sidebar-auth-btn" onClick={()=>void act(async()=>{streamAbort.current?.abort();await onSignOut();})}>Sign out</button>}
            {authUser?.provider === "local" && onConnectGoogle && <button className="cr-sidebar-auth-btn" onClick={onConnectGoogle}>Connect Google</button>}
            <button
              aria-label="Toggle theme"
              onClick={() => updateTheme(theme === "dark" ? "light" : "dark")}
            >
              {theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}
            </button>
            </div>
          </div>
        </div>
      </aside>
      {mobile && <div className="scrim" onClick={() => setMobile(false)} />}
      <div className="main">
        <header>
          <div className="breadcrumbs">
            <button
              className="mobile-menu"
              onClick={() => setMobile(!mobile)}
              aria-label="Open navigation"
            >
              <Menu size={20} />
            </button>
            <span>Workspace</span>
            <ChevronRight size={14} />
            <strong>{page}</strong>
          </div>
          <div className="header-right">
            <CurrencySelector />
            <span className="environment">
              <span className="health-dot" />
              Local environment
            </span>
            <select aria-label="Inference provider" value={providerMode} onChange={e=>{const value=e.target.value;setProviderMode(value);api("/providers/mode",{provider_mode:value}).catch(error=>setError(error.message));}}><option value="HYBRID_FREE">Hybrid · free providers</option><option value="LOCAL_ONLY">Local only</option><option value="GEMINI_ONLY">Gemini only</option></select>
                <select
              aria-label="Execution mode"
              value={mode}
              disabled={Boolean(authUser?.is_guest) || running || benchmark?.status === "running"}
              onChange={(e) => {
                setMode(e.target.value);
                setRun(null);
                setPlan(null);
                setBenchmark(null);
              }}
            >
              {!authUser?.is_guest && <option value="live">Live mode</option>}
              <option value="sandbox">Sandbox / Test</option>
            </select>
          </div>
        </header>
        <main ref={pageMain} className="page-main">
          {mode === "sandbox" && (
            <div className="sandbox-banner">
              <FlaskConical size={15} /> Sandbox mode · Deterministic fixtures.
              No live AI inference or live benchmark claims.
            </div>
          )}
          {(error || registry.isError) && (
            <div role="alert" className="alert">
              <AlertCircle size={18} />
              <span>
                {error ||
                  "Backend unavailable. Start the API on 127.0.0.1:8000."}
              </span>
              <button aria-label="Dismiss error" onClick={() => setError("")}>
                <X size={16} />
              </button>
            </div>
          )}
          {notice && (
            <div role="status" className="toast">
              <Check size={16} />
              {notice}
            </div>
          )}
          <div className="page-heading">
            <div>
              <div className="eyebrow">
                {page === "Overview"
                  ? "YOUR INFERENCE COMMAND CENTER"
                  : page === "Inference Studio"
                    ? "INTELLIGENCE, ROUTED INTELLIGENTLY."
                    : "COGNIXROUTE / WORKSPACE"}
              </div>
              <h1>
                {page === "Overview"
                  ? "Workspace overview"
                  : page === "Welcome"
                    ? "Intelligence, routed intelligently."
                    : page}
              </h1>
              {page !== "Adaptive Learning" && <p>
                {page === "Overview"
                  ? "Every request. The right architecture. A clearer picture."
                  : page === "Inference Studio"
                    ? "Give your request a purpose-built computational pathway."
                    : page === "Benchmark Arena"
                      ? "Compare identical requests. Measure the trade-offs."
                      : page === "Knowledge Base"
                        ? "Ground answers in your own documents and evidence."
                        : "Transparent decisions. Observable computation."}
              </p>}
            </div>
            {page === "Overview" && (
              <button
                className="primary"
                onClick={() => nav("Inference Studio")}
              >
                <Plus size={17} />
                New inference
              </button>
            )}
            {page === "Inference Studio" && (
              <Tag tone={running ? "cyan" : "green"}>
                {running ? "EXECUTING" : "ENGINE READY"}
              </Tag>
            )}
          </div>
          {page === "Welcome" && (
            <>
              <section className="hero panel">
                <div>
                  <Tag>SNH’26 / SNH-AI-02</Tag>
                  <h2>
                    One input.
                    <br />A smarter path
                    <br />
                    to every answer.
                  </h2>
                  <p>
                    CognixRoute assembles models, evidence and tools around your
                    request, then checks the result within a bounded budget.
                  </p>
                  <div className="button-row">
                    <button
                      className="primary"
                      onClick={() => nav("Inference Studio")}
                    >
                      <Play size={16} />
                      Launch Inference Studio
                    </button>
                    <button onClick={() => nav("Documentation")}>
                      View architecture
                    </button>
                  </div>
                </div>
                <div className="hero-visual">
                  <Network size={180} />
                  <span>ANALYZE · ROUTE · EXECUTE · VERIFY</span>
                </div>
              </section>
              <div className="three-grid">
                {[
                  [
                    "Capability-aware planning",
                    "Feasible graphs compete on expected quality, latency and resource usage.",
                  ],
                  [
                    "Bounded by design",
                    "Call limits, deadlines and escalation caps keep inference under control.",
                  ],
                  [
                    "Evidence you can inspect",
                    "Read graph nodes, actual tool outputs, citations and persistent traces.",
                  ],
                ].map(([a, b]) => (
                  <section className="panel" key={a}>
                    <h3>{a}</h3>
                    <p>{b}</p>
                  </section>
                ))}
              </div>
            </>
          )}
          {page === "Overview" && (
            <>
              {metricCards()}
              <section className="insight-strip">
                <div className="strip-icon">
                  <Network size={24} />
                </div>
                <div>
                  <strong>Built for the request. Optimized for the outcome.</strong>
                  <p>
                    {m.attempted
                      ? `${m.local_only ?? 0} of ${m.attempted} requests completed with zero model calls · success rate ${pct(m.success_rate)} · escalation rate ${pct(m.escalation_rate)}`
                      : "Your routing engine balances capability, quality, latency and budget for every input."}
                    {m.legacy_excluded ? ` · ${m.legacy_excluded} legacy v0.2 traces excluded from these metrics` : ""}
                  </p>
                </div>
                <button onClick={() => nav("Adaptive Learning")}>
                  Explore routing <ChevronRight size={15} />
                </button>
              </section>
              <div className="dashboard-grid overview-grid">
                <HistoricalPerformance runs={benchmarks.data||[]} mode={mode}/>
                <section className="panel component-health">
                  <div className="panel-heading">
                    <div>
                      <h2>Component health</h2>
                      <p>Functional tests and provider state, without assumptions</p>
                    </div>
                    <Boxes size={18} />
                  </div>
                  <div className="component-list" tabIndex={0} aria-label="Registered components">
                    {components.map((c) => (
                      <div className="component-row" key={c.id} title={c.reason}>
                        <span className="component-icon">{c.kind === "tool" ? <Calculator size={17} /> : <BrainCircuit size={17} />}</span>
                        <div>
                          <strong>{c.name}</strong>
                          <small>{c.kind === "tool" ? "Local · functional test " + (c.health?.functional_test ? "passed" : "not passed") : (c.fallback_active ? "Fallback · " : "") + (c.model || "Model not configured")}</small>
                        </div>
                        <span className={"component-status " + (c.available ? "online" : "offline")}><i className={"health-dot " + (!c.available ? "error" : "")} />{c.available ? "Available" : c.enabled === false ? "Disabled" : ({exhausted:"Quota exhausted",cooldown:"Cooling down",unverified:"Not tested",degraded:"Degraded",auth_error:"Access error",circuit_open:"Temporarily unavailable"} as Record<string,string>)[c.status] || "Unavailable"}</span>
                      </div>
                    ))}
                  </div>
                  <div className="health-summary">
                    <ShieldCheck size={17} />
                    <span>
                      {available.length} / {components.length} components available <small>Local tools work without API credentials.</small>
                    </span>
                  </div>
                  <button className="full subtle" onClick={() => nav("Model Registry")}>
                    Manage registry <ChevronRight size={15} />
                  </button>
                </section>
              </div>
              <section className="panel recent">
                <div className="panel-heading">
                  <div>
                    <h2>Recent executions</h2>
                    <p>The path behind every response</p>
                  </div>
                  <button className="subtle" onClick={() => nav("Execution Traces")}>
                    View all traces <ChevronRight size={15} />
                  </button>
                </div>
                {traceTable(data.slice(0, 6))}
              </section>
              <div className="overview-usage-grid">
                <UsageTable kind="model" usage={m.model_usage}/>
                <UsageTable kind="tool" usage={m.tool_usage}/>
              </div>
            </>
          )}
          {page === "Inference Studio" && (
            <>
              <div className="studio">
                <section className="panel input-panel">
                  <div className="panel-heading">
                    <h2>Request input</h2>

                  </div>
<div className="input-scroll" tabIndex={0} aria-label="Request controls">
                  <label title="Selected documents are searched by the retriever. With none selected, explicit document questions search all indexed documents.">Knowledge sources</label>
                  <select aria-label="Add knowledge source" value="" onChange={(e) => e.target.value && setSelectedDocs((v) => Array.from(new Set([...v, e.target.value])))}>
                    <option value="">Select an indexed document</option>
                    {docs.data?.map((d: Data) => (
                      <option key={d.id} value={d.id}>
                        {d.name}
                      </option>
                    ))}
                  </select>
                  {selectedDocs.map((id) => (
                    <div className="file-chip" key={id}>
                      {docs.data?.find((d: Data) => d.id === id)?.name || "Document"}
                      <button aria-label="Remove source" onClick={() => setSelectedDocs((v) => v.filter((x) => x !== id))}>
                        <X size={12} />
                      </button>
                    </div>
                  ))}
                  <label htmlFor="prompt">What would you like to solve?</label>
                  <textarea
                    id="prompt"
                    value={prompt}
                    onChange={(e) => {
                      setPrompt(e.target.value);
                      if (error) setError("");
                    }}
                    onKeyDown={(e) => {
                      if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !running) start();
                    }}
                    placeholder="Ask a question, explore a document, or run a calculation…"
                    rows={7}
                    maxLength={16000}
                  />
                  <div className="input-foot">
                    <span>{prompt.length.toLocaleString()} / 16,000</span>
                    <label className="upload-inline" title="PDF/TXT become searchable documents; CSV, WAV/MP3 are attached to this request">
                      <Upload size={15} />
                      Attach files
                      <input type="file" multiple onChange={(e) => upload(e.target.files)} accept=".pdf,.txt,.md,.docx,.xlsx,.json,.csv,.mp3,.wav" />
                    </label>
                  </div>
                  <p className="privacy">Uploaded content may be sent to your configured model provider during live inference. Stored locally until deleted.</p>
                  {uploading && <p role="status">Processing upload…</p>}
                  {attachments.map((a) => (
                    <div className="file-chip" key={a.id} title={a.metadata ? JSON.stringify(a.metadata) : a.mime}>
                      {a.name}
                      <button aria-label={"Remove " + a.name} onClick={() => setAttachments((v) => v.filter((x) => x.id !== a.id))}>
                        <X size={12} />
                      </button>
                    </div>
                  ))}
                  <div className="section-line" />
                  <label title={TIPS.profile}>
                    Optimization profile <Info size={12} />
                  </label>
                  <div className="segmented">
                    {["auto", "economy", "speed", "accuracy", "custom"].map((p) => (
                      <button key={p} className={p === profile ? "selected" : ""} onClick={() => setProfile(p)} title={TIPS.profile}>
                        {p}
                      </button>
                    ))}
                  </div>
                  {profile === "custom" &&
                    Object.entries(weights).map(([k, v]) => (
                      <label key={k}>
                        {k} weight
                        <input aria-label={k + " weight"} type="number" min="0" max="1" step=".05" value={v} onChange={(e) => setWeights({ ...weights, [k]: Math.max(0, Math.min(1, Number(e.target.value))) })} />
                      </label>
                    ))}
                  <div className="two-grid">
                    <label title={TIPS.calls}>
                      Max model calls
                      <input type="number" min="0" max="20" value={maxCalls} onChange={(e) => setMaxCalls(Number(e.target.value))} />
                    </label>
                    <label title={TIPS.deadline}>
                      Deadline (s)
                      <input type="number" min="1" max="300" value={seconds} onChange={(e) => setSeconds(Number(e.target.value))} />
                    </label>
                  </div>
                  <div className="two-grid">
                    <label title={TIPS.cost}>
                      Max API cost ({currency.currency})
                      <BudgetInput valueUsd={maxCost} onChangeUsd={setMaxCost} />
                    </label>
                    <label title={TIPS.escalations}>
                      Max escalations
                      <input type="number" min="0" max="4" value={escalations} onChange={(e) => setEscalations(Number(e.target.value))} />
                    </label>
                  </div>
                  {providerMode!=="GEMINI_ONLY"&&<label>Local memory cap estimate (MB, optional)<input type="number" min="128" max="32768" value={memoryCap} onChange={e=>setMemoryCap(e.target.value)} placeholder="Hardware-safe default"/></label>}
                  <label title={TIPS.threshold}>
                    Confidence threshold <span className="float">{threshold.toFixed(2)}</span>
                    <input type="range" min=".1" max=".99" step=".01" value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
                  </label>
                  {mode === "sandbox" && (
                    <label title="Sandbox-only, clearly labelled simulated failures to demonstrate recovery">
                      Controlled fault injection (simulated)
                      <select value={fault} onChange={(e) => setFault(e.target.value)}>
                        <option value="">None</option>
                        <option value="verification_failure">Failed verification</option>
                        <option value="http_429">HTTP 429 on first model</option>
                        <option value="timeout">Provider timeout</option>
                        <option value="advanced_unavailable">Advanced model unavailable</option>
                        <option value="verifier_unavailable">Verifier unavailable</option>
                        <option value="invalid_tool_args">Invalid tool arguments</option>
                      </select>
                    </label>
                  )}
                  <button className="primary full" disabled={running || uploading || !prompt.trim()} onClick={() => start()}>
                    <Play size={15} />
                    {running ? "Inference running…" : "Run inference"}
                  </button>
                  {running && run?.id && (
                    <button className="full danger" onClick={() => act(async () => setNotice((await api("/runs/" + run.id + "/cancel", {})).note))}>
                      <Square size={14} />
                      Cancel execution
                    </button>
                  )}
                  <div className="examples">
                    <label>TRY AN EXAMPLE</label>
                    {examples.map(([label, text]) => (
                      <button key={label} onClick={() => setPrompt(text)} title={text}>
                        <span>{label}</span>
                        <ChevronRight size={14} />
                      </button>
                    ))}
                  </div>
</div>
                </section>
                <div className="studio-center">
                  <section className="panel graph-panel">
                    <div className="panel-heading">
                      <div>
                        <h2>Execution graph</h2>
                        <p>{plan?.rationale ? `Backend-generated DAG · route ${plan.id}${(run?.plans?.length ?? 0) > 1 ? ` · attempt ${run?.plans?.length}` : ""}` : "Your request determines the architecture."}</p>
                      </div>
                      <Tag tone="neutral">{plan?.nodes?.length || 0} NODES</Tag>
                    </div>
                    <div className="graph-canvas">
                      <Graph plan={graphHistory(plan, run)} onNode={setNode} />
                    </div>
                    <div className="graph-footer">
                      <span>
                        <i className="blue-dot" />
                        Model
                      </span>
                      <span>
                        <i className="purple-dot" />
                        Tool
                      </span>
                      <span>
                        <i className="green-dot" />
                        Validation
                      </span>
                      <span>Click a node to inspect · scroll to zoom · drag to pan</span>
                    </div>
                  </section>
                  {node && (
                    <section className="panel node-detail">
                      <div className="panel-heading">
                        <h2>
                          {node.id} / {node.component}
                        </h2>
                        <button aria-label="Close node details" onClick={() => setNode(null)}>
                          <X size={16} />
                        </button>
                      </div>
                      <div className="key-value"><span>Operation</span><b>{node.operation}</b></div>
                      <div className="key-value"><span>Kind</span><b>{node.kind}{node.model ? " · " + node.model : ""}</b></div>
                      <div className="key-value"><span>Status</span><b><Tag tone={STATUS_TONE[node.status] || "neutral"}>{node.status}</Tag></b></div>
                      <div className="key-value"><span>Execution time</span><b>{ms(node.duration_ms)}</b></div>
                      {node.kind === "model" && (
                        <div className="key-value"><span>Tokens (in / out / total)</span><b>{node.usage?.promptTokenCount ?? "—"} / {node.usage?.candidatesTokenCount ?? "—"} / {node.usage?.totalTokenCount ?? "—"} · attempts {node.attempts}</b></div>
                      )}
                      {node.error && <p className="termination"><AlertCircle size={15} /> {node.failure_category ? node.failure_category + ": " : ""}{node.error}</p>}
                      {node.input != null && (<><label>Sanitized input</label><pre>{JSON.stringify(node.input, null, 2)}</pre></>)}
                      <label>Output</label>
                      <pre>{node.output == null ? "—" : JSON.stringify(node.output, null, 2)}</pre>
                    </section>
                  )}
                  <section className="panel answer-panel">
                    <div className="panel-heading">
                      <div>
                        <h2>Final Response</h2>
                        <p>
                          {run?.status || "Awaiting execution"}
                          {run?.simulated ? " · SANDBOX FIXTURE" : ""}
                        </p>
                      </div>
                      <div className="button-row">
                        <button aria-label="Copy response" disabled={!run?.answer} onClick={() => act(async () => { await navigator.clipboard.writeText(run!.answer); setNotice("Response copied"); })}>
                          <Copy size={15} />
                        </button>
                        <button aria-label="Download execution report" disabled={!run?.id || running} onClick={() => act(async () => download("cognixroute-trace-" + run!.id.slice(0, 8) + ".json", withCurrencyReport(await api("/runs/" + run!.id))))}>
                          <Download size={15} />
                        </button>
                      </div>
                    </div>
                    <div className="answer-scroll" tabIndex={0} aria-label="Response content">
                    {run?.answer ? (
                      <>
                        <Response text={run.answer} />
                        <ResponseCharts charts={run.charts} />
                        {!running&&run.id&&<Feedback key={run.id} id={run.id}/>}
                        {run.verification?.status && (
                          <p className="check-line">
                            <Tag tone={verificationTone(run.verification.status)}>{verificationLabel(run.verification.status)}</Tag>
                          </p>
                        )}
                        {run.steps?.length > 0 && (
                          <>
                            <details><summary>Calculation details</summary>
                            {run.steps.map((s: string, i: number) => (
                              <div className="check-line" key={i}>
                                <ChevronRight size={13} />
                                <Response text={s} />
                              </div>
                            ))}
                            </details>
                          </>
                        )}
                        {run.citations?.filter((h: Data) => !run.answer.includes(h.citation)).slice(0, 5).map((h: Data) => (
                          <div className="citation" key={h.chunk_id || h.document_id + h.chunk}>
                            <Database size={14} />
                            {h.citation}
                          </div>
                        ))}
                        {run.termination && run.status !== "completed" && (
                          <p className="termination">
                            <ShieldCheck size={15} />
                            Termination: {run.termination}
                          </p>
                        )}
                        {run.error && run.status !== "completed" && (
                          <p className="termination">
                            <AlertCircle size={15} />
                            {run.error.category}: {run.error.message}
                          </p>
                        )}
                      </>
                    ) : (
                      <Empty title={running ? "Computing your answer…" : "The result, with its reasoning path"} detail="Responses include observable checks and sources. Private model reasoning is never exposed." />
                    )}
                    {run?.id && <ExecutionStageGraph trace={run}/>}
                    <details className="execution-graph-history"><summary>Conversation execution history</summary>{normalExecutions(data,benchmarks.data||[]).filter(r=>r.id!==run?.id).map(row=><SavedExecutionGraph key={row.id} row={row}/>)}</details>
                    </div>
                  </section>
                </div>
                  <RouteIntelligence run={run} plan={plan} alternatives={alternatives} running={running || !prompt.trim()} onExecute={(id) => start(id)} />
              </div>
            </>
          )}
          {page === "Execution Traces" && (
            <><ActivityHistory mode={mode} onReuse={async r=>{setPrompt(r.prompt);setSelectedDocs((r.document_ids||[]).filter((id:string)=>docs.data?.some((d:Data)=>d.id===id)));const restored=await Promise.allSettled((r.attachment_ids||[]).map((id:string)=>api('/attachments/'+id+'/metadata')));setAttachments(restored.filter(x=>x.status==='fulfilled').map(x=>(x as PromiseFulfilledResult<Data>).value));setRun(null);nav("Inference Studio");setNotice("Question and available files restored. Review before running.");}} onBenchmark={id=>{setBench(v=>({...v,dataset:id}));nav("Benchmark Arena");}}/>
            <section className="panel">
              <div className="panel-heading">
                <div className="search">
                  <Search size={16} />
                  <input aria-label="Search execution traces" placeholder="Search request, ID or component…" value={filter} onChange={(e) => setFilter(e.target.value)} />
                </div>
                <select aria-label="Filter complexity" value={traceFilter} onChange={(e) => setTraceFilter(e.target.value)}>
                  {["all", "simple", "moderate", "complex", "high-risk"].map((x) => (
                    <option key={x}>{x}</option>
                  ))}
                </select>
                <select aria-label="Filter status" value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
                  {["all", "completed", "uncertain", "needs_clarification", "unsupported", "failed", "no_feasible_route", "stopped", "cancelled", "error"].map((x) => (
                    <option key={x}>{x}</option>
                  ))}
                </select>
                <button onClick={() => download("execution-traces.json", withCurrencyReport(data))}>
                  <Download size={15} />
                  Export JSON
                </button>
              </div>
              {traceTable(
                data.filter((t) => {
                  const hay = (t.prompt + " " + t.id + " " + (t.plans?.at(-1)?.id || "") + " " + (t.plans || []).flatMap((p: Data) => p.nodes.map((n: Data) => n.component)).join(" ")).toLowerCase();
                  const cx = t.analysis?.risk === "high" ? "high-risk" : t.analysis?.complexity || t.analysis?.category;
                  return hay.includes(filter.toLowerCase()) && (traceFilter === "all" || cx === traceFilter) && (statusFilter === "all" || t.status === statusFilter);
                }),
              )}
            </section></>
          )}
          {page === "Model Registry" && (
            <>
              <div className="info-note registry-notice">
                <ShieldCheck size={17} />
                <p>
                  Gemini API key {providerStatus.data?.key_configured ? `configured (fingerprint ${providerStatus.data.key_fingerprint})` : "not configured"} · credentials stay on the server.
                  {!providerStatus.data?.key_configured && <span> Restore your existing GEMINI_API_KEY in the configuration file, then reload.</span>}
                  {providerStatus.data?.env_file && <span> Configuration file: {providerStatus.data.env_file}{providerStatus.data.env_exists ? "" : " (missing)"}.</span>}
                  {Object.keys(providerStatus.data?.shared_models || {}).length > 0 &&
                    ` Shared model: ${Object.entries(providerStatus.data.shared_models).map(([mm, t]) => `${mm} → ${(t as string[]).join(" + ")}`).join("; ")} — one quota; verification prefers a different model.`}
                </p>
                <button
                  onClick={() =>
                    act(async () => {
                      const r = await api("/providers/reload", {});
                      await Promise.all([providerStatus.refetch(), registry.refetch()]);
                      setNotice(r.changed ? "New credentials loaded; cached health state reset" : "Configuration reloaded (key unchanged)");
                    })
                  }
                >
                  <RefreshCw size={14} /> Reload .env
                </button>
              </div>
              <div className="info-note"><p>Free-tier-only: {providerStatus.data?.free_tier_only ? "enforced" : "disabled"}. {(providerStatus.data?.providers || []).map((p: Data) => `${p.provider}: ${p.configured ? p.status : "Not Configured"} · ${p.model_count} catalog models · quota ${p.remaining_quota ?? "unknown"}`).join(" | ")}. Catalog discovery does not prove functional availability.</p></div>
              <div className="registry-grid">
                {components.map((c) => (
                  <section className="panel registry-card" key={c.id}>
                    <header className="registry-card-header">
                    <div className="panel-heading">
                      <span className="big-icon">{c.kind === "tool" ? <Zap size={22} /> : <BrainCircuit size={22} />}</span>
                      <Tag tone={!c.enabled ? "neutral" : c.available ? "green" : "amber"}>{!c.enabled ? "DISABLED" : c.available ? String(c.status || "available").toUpperCase() : "UNAVAILABLE"}</Tag>
                    </div>
                    <h2>{c.name}</h2>
                    </header>
                    <div className="registry-card-content" tabIndex={0} aria-label={`${c.name} details`}>
                    <p>{c.provider}</p>
                    <code>{c.model || (c.kind === "tool" ? "Local deterministic tool" : c.configuration)}</code>
                    {c.fallback_active && <small>Operational fallback · Primary: {c.primary_model} ({c.primary_health?.status}). Reduced model capability may apply.</small>}
                    {c.fallbacks?.length > 0 && <small>Fallbacks: {c.fallbacks.join(", ")}</small>}
                    {c.shared_with?.length > 0 && <small>Shares model and quota with: {c.shared_with.join(", ")}</small>}
                    {!c.available && <small>{c.reason}</small>}
                    {!c.available && c.recovery_at && <small>Next eligible recovery check: {new Date(c.recovery_at * 1000).toLocaleString()} (provider reset is not guaranteed)</small>}
                    <div className="tags">
                      {(c.operations || []).map((cap: string) => (
                        <Tag tone="neutral" key={cap}>
                          {cap}
                        </Tag>
                      ))}
                      {(c.modalities || []).map((x: string) => (
                        <Tag tone="cyan" key={x}>
                          {x}
                        </Tag>
                      ))}
                    </div>
                    {c.kind === "model" && c.health && (
                      <>
                        <div className="key-value"><span>Success / failure</span><b>{c.health.success_count ?? 0} / {c.health.failure_count ?? 0}{c.health.failure_rate != null ? ` (${pct(c.health.failure_rate)})` : ""}</b></div>
                        <div className="key-value"><span>Median successful latency</span><b>{ms(c.health.median_success_latency_ms)}</b></div>
                        <div className="key-value"><span>Last success / failure</span><b>{c.health.last_success ? new Date(c.health.last_success * 1000).toLocaleTimeString() : "—"} / {c.health.last_failure ? new Date(c.health.last_failure * 1000).toLocaleTimeString() : "—"}</b></div>
                        {c.health.last_error && <small>Last error: {c.health.last_error_category} — {c.health.last_error}</small>}
                        {c.health.cooldown_until && <small>Cooling down until {new Date(c.health.cooldown_until * 1000).toLocaleString()}</small>}
                        <div className="key-value"><span>Provider state</span><b>{c.health.provider_status || "Unknown"}</b></div><div className="key-value"><span>Requests remaining (last reported)</span><b>{c.health.remaining_provider_quota ?? "Unknown"}</b></div><div className="key-value"><span>Observed requests today (Pacific counter)</span><b>{c.health.requests_today ?? 0}{c.health.limits?.rpd ? ` / ${c.health.limits.rpd}` : ""}</b></div>
                        {c.functional_test?.at && <div className="key-value"><span>Functional role test</span><b>{c.functional_test.ok ? "passed" : "failed"} · {new Date(c.functional_test.at * 1000).toLocaleTimeString()}</b></div>}
                        {c.functional_test?.latency_ms != null && <div className="key-value"><span>Functional test response time</span><b>{ms(c.functional_test.latency_ms)}</b></div>}
                      </>
                    )}
                    {c.kind === "tool" && c.health?.last_test && (
                      <div className="key-value"><span>Functional test</span><b>{c.health.functional_test ? "passed" : "failed"} · {new Date(c.health.last_test.at * 1000).toLocaleTimeString()}</b></div>
                    )}
                    <div className="key-value">
                      <span>Pricing</span>
                      <b title={c.pricing?.confidence || ""}>
                        {c.kind === "tool" ? money(0) + " external API" : c.pricing ? `$${c.pricing.input} in / $${c.pricing.output} out per 1M (${c.pricing.basis})` : "Unavailable"}
                      </b>
                    </div>
                    </div>
                    <footer className="button-row registry-card-footer">
                      <button
                        title={c.kind === "model" ? "Role-specific provider test; successful checks cached for 6 hours. Failed primaries may use a configured fallback." : "Runs the tool on a real functional input"}
                        onClick={() =>
                          act(async () => {
                            const r = await api("/registry/" + c.id + "/test?mode=" + mode + "&provider_mode=" + providerMode, {});
                            await registry.refetch();
                            setNotice(r.ok ? `Test passed${r.cached ? " (cached functional check)" : ""}${r.latency_ms ? " · " + ms(r.latency_ms) : ""}` : `Test failed: ${r.error || r.category || "see details"}`);
                          })
                        }
                      >
                        Test connection
                      </button>
                      <button
                        onClick={() =>
                          act(async () => {
                            await api("/registry/" + c.id, { enabled: !c.enabled }, "PATCH");
                            await registry.refetch();
                            setNotice(`${c.name} ${c.enabled ? "disabled: routes using it are now rejected" : "enabled"}`);
                          })
                        }
                      >
                        {c.enabled ? "Disable" : "Enable"}
                      </button>
                    </footer>
                  </section>
                ))}
              </div>
            </>
          )}
          {page === "Knowledge Base" && (
            <>
              <label className="dropzone" onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); upload(e.dataTransfer.files); }}>
                <span className="big-icon">
                  <Upload size={25} />
                </span>
                <strong>{uploading ? "Processing files…" : "Drop knowledge here. Give answers a source."}</strong>
                <span>PDF, TXT, Markdown, DOCX, XLSX and JSON documents · CSV and audio for inference · Max 8 MB</span>
                <span className="button">Browse files</span>
                <input type="file" multiple aria-label="Upload knowledge files" accept=".txt,.pdf,.md,.docx,.xlsx,.json,.csv,.mp3,.wav" onChange={(e) => upload(e.target.files)} />
              </label>
              <div className="info-note">
                <Database size={17} />
                <p>
                  Documents are split into section-aware, sentence-bounded chunks with page and section metadata, indexed locally, and ranked by stemmed BM25, a corpus-fitted latent semantic index, hashed-vector cosine and query-term coverage. This local semantic model has limited synonym understanding; it is not a pretrained language encoder. Retrieval needs no external model. Duplicate uploads are detected by SHA-256. Document text is treated as untrusted data.
                </p>
              </div>
              <DocumentLibrary documents={docs.data||[]} selected={selectedDocs} onSelect={setSelectedDocs} onRefresh={()=>docs.refetch()}/>
              <section className="panel"><h2>Ask your documents</h2><p>{selectedDocs.length} selected documents. Answers use only selected evidence.</p><label>Document question<textarea value={prompt} onChange={e=>setPrompt(e.target.value)} rows={3}/></label><button className="primary" disabled={running||!selectedDocs.length||!prompt.trim()} onClick={()=>start(undefined,true)}>Analyze documents</button>{run?.prompt===prompt&&JSON.stringify(run.document_ids||[])===JSON.stringify(selectedDocs)&&<div className="document-answer"><Response text={run.answer||run.termination||'Processing…'}/>{run.confidence&&<p>{verificationLabel(run.confidence.status)}</p>}</div>}</section>
              <section className="panel retrieval-test">
                <h2>Test retrieval</h2>
                <div className="button-row">
                  <input aria-label="Retrieval question" value={retrieveQuery} onChange={(e) => setRetrieveQuery(e.target.value)} placeholder="What is the probation period?" />
                  <button
                    disabled={!retrieveQuery.trim()}
                    onClick={() => act(async () => setHits(await api("/retrieve", { query: retrieveQuery, ids: selectedDocs.length ? selectedDocs : docs.data?.slice(0, 8).map((d: Data) => d.id) || [] })))}
                  >
                    Retrieve evidence
                  </button>
                </div>
                {hits?.map((h) => (
                  <div className="evidence" key={h.chunk_id}>
                    <Tag>{h.citation}</Tag>
                    <b>
                      relevance {h.relevance} · chunk {h.chunk_id} · BM25 {h.bm25} · semantic {h.semantic_score??"Unavailable"} · {ms(h.retrieval_ms)}
                    </b>
                    <p>{h.text}</p>
                  </div>
                ))}
                {hits?.length === 0 && <p>No relevant evidence found: the selected documents do not appear to contain this information.</p>}
              </section>
            </>
          )}
          {page === "Benchmark Arena" && (
            <>
              <div className="benchmark-workspace"><div className="benchmark-setup" tabIndex={0} aria-label="Benchmark setup">
              <DatasetManager datasets={benchSets.data?.datasets||[]} selected={bench.dataset} onDirty={setDatasetDirty} onSelect={(id) => {setBench(current=>({...current,dataset:id,categories:[]}));setEstimate(null);}} />
              <section className="panel benchmark-config">
                <div>
                  <Tag tone="purple">PAIRED EVALUATION</Tag>
                  <h2>Adaptive routing vs. a fixed pipeline</h2>
                  <p>Run identical cases through adaptive routing and your selected fixed model.</p>
                  <details><summary>Evaluation method and safeguards</summary><p>Same evidence, resource limits and alternating execution order. The fixed pipeline uses one selected model without escalation or local maths tools. Expected answers remain private to the evaluator.</p><small>Numeric and accepted-form checks or labelled keyword rubrics. Live runs consume provider quota; sandbox fixtures cannot establish AI accuracy. Resource estimates appear before confirmation.</small></details>
                </div>
                <div>
                  <div className="two-grid">
                    <label>
                      Fixed baseline
                      <select value={bench.baseline} onChange={(e) => setBench({ ...bench, baseline: e.target.value })}>
                        {(benchSets.data?.baselines || ["fixed_medium"]).map((b: string) => (
                          <option key={b}>{b}</option>
                        ))}
                      </select>
                    </label>
                  </div>
                  <label>
                    Optimization profile
                    <select value={profile === "custom" ? "auto" : profile} onChange={(e) => setProfile(e.target.value)}>
                      {["auto", "economy", "speed", "accuracy"].map((p) => (
                        <option key={p}>{p}</option>
                      ))}
                    </select>
                  </label>
                  <div className="button-row">
                    <button
                      className="primary"
                      disabled={datasetDirty || benchmark?.status === "running" || benchSets.data?.datasets?.find((d:Data)=>d.id===bench.dataset)?.runnable === false}
                      onClick={() =>
                        act(async () => {
                          const resource = await api("/benchmarks/estimate", {mode,provider_mode:providerMode,profile:profile === "custom"?"auto":profile,dataset:bench.dataset,baseline:bench.baseline,threshold:bench.threshold,max_seconds:bench.maxSeconds,max_total_cost:bench.maxCostUsd === ""?null:Number(bench.maxCostUsd),budget_currency:"USD"});
                          setEstimate(resource);
                          if (mode === "live" && !window.confirm(`Run ${resource.cases} cases through both pipelines? Estimated API cost: ${money(resource.estimated_cost_usd,undefined,resource.exchange_rate)}. Fixed calls: ${resource.fixed_model_calls}; adaptive upper estimate: ${resource.adaptive_model_calls_upper_estimate}. ${resource.warning||""}`)) return;
                          const b = await api("/benchmarks", { mode, provider_mode:providerMode, profile: profile === "custom" ? "auto" : profile, dataset: bench.dataset, count: bench.count ? Number(bench.count) : null, categories: bench.categories.length ? bench.categories : null, baseline: bench.baseline, threshold:bench.threshold, max_seconds:bench.maxSeconds, max_total_cost:bench.maxCostUsd === ""?null:Number(bench.maxCostUsd), budget_currency:"USD" });
                          setBenchRow(null);
                          setBenchmark({ ...b, status: "running", completed: 0, total: 0, rows: [] });
                        })
                      }
                    >
                      <Play size={16} />
                      Run benchmark
                    </button>
                    {benchmark?.status === "running" && (
                      <button className="danger" onClick={() => act(() => api("/benchmarks/" + benchmark.id + "/cancel", {}))}>
                        Cancel benchmark
                      </button>
                    )}
                  </div>

                  {datasetDirty && <p>Save the edited dataset before running.</p>}
                  {estimate && (
                    <div><small>
                      {estimate.cases} cases · ~{estimate.likely_local_only_cases} likely local-only · adaptive ≤{estimate.adaptive_model_calls_upper_estimate} model calls · fixed {estimate.fixed_model_calls} calls on {estimate.fixed_model || estimate.fixed_tier}. {estimate.warning}
                    </small><p>Estimated tokens: {estimate.estimated_tokens?.toLocaleString() ?? "Unavailable"} · Estimated cost: {money(estimate.estimated_cost_usd,undefined,estimate.exchange_rate)} · Estimated duration: {ms(estimate.estimated_duration_ms)}</p><details><summary>Quota requirements</summary><pre>{JSON.stringify(estimate.quota_requirements,null,2)}</pre></details></div>
                  )}
                </div>
              </section>
              </div><div className="benchmark-results" tabIndex={0} aria-label="Benchmark results">
              {benchmark && (
                <section className="panel">
                  <div className="panel-heading">
                    <h2>Evaluation progress</h2>
                    <Tag>
                      {benchmark.status} · {benchmark.completed}/{benchmark.total || "…"}
                    </Tag>
                  </div>
                  <div className="progress">
                    <i style={{ width: (benchmark.total ? (benchmark.completed / benchmark.total) * 100 : 0) + "%" }} />
                  </div>
                  {benchmark.current && benchmark.status === "running" && <small>Running {benchmark.current}</small>}
                  {benchmark.error && <p className="termination"><AlertCircle size={15} /> {benchmark.error}</p>}
                </section>
              )}
              {(benchmark?.summary ? [benchmark] : benchmarks.data || []).slice(0, 1).map((b: Data) => (
                <section className="panel" key={b.id}>
                  <div className="panel-heading">
                    <div>
                      <h2>Measured comparison</h2>
                      <p>
                        {b.mode} · {b.dataset} v{b.dataset_version} · baseline {b.baseline} · {b.rows?.length || 0} executions · {b.note}
                      </p>
                    </div>
                    <div className="button-row">
                      <button onClick={() => download("benchmark-" + b.id.slice(0, 8) + ".json", withCurrencyReport(b,b.exchange_rate))}>
                        <Download size={15} />
                        JSON
                      </button>
                      <button onClick={() => act(async () => download("benchmark-" + b.id.slice(0, 8) + ".csv", await api("/benchmarks/" + b.id + "/export.csv?display_currency=" + currency.currency), true))}>CSV</button>
                    </div>
                  </div>
                  {b.summary?.adaptive?.attempted ? (
                    <>
                      <div className="metrics">
                        {[
                          ["Task success (adaptive / fixed)", `${pct(b.summary.adaptive.task_success_rate)} / ${pct(b.summary.fixed.task_success_rate)}`, b.summary.accuracy_difference != null ? `Δ ${(b.summary.accuracy_difference * 100).toFixed(1)} pts` : ""],
                          ["Timeout rate (adaptive / fixed)", `${pct(b.summary.adaptive.timeout_rate)} / ${pct(b.summary.fixed.timeout_rate)}`, "Actual timeout/deadline outcomes"],
                          ["Failure rate (adaptive / fixed)", `${pct(b.summary.adaptive.failure_rate)} / ${pct(b.summary.fixed.failure_rate)}`, "All attempted cases retained"],
                          ["Local execution (adaptive / fixed)", `${b.summary.adaptive.local_execution_percentage == null ? "Unavailable" : `${b.summary.adaptive.local_execution_percentage}%`} / ${b.summary.fixed.local_execution_percentage == null ? "Unavailable" : `${b.summary.fixed.local_execution_percentage}%`}`, "No cloud model used"],
                          ["Failover recovery (adaptive / fixed)", `${pct(b.summary.adaptive.failover_recovery_rate)} / ${pct(b.summary.fixed.failover_recovery_rate)}`, "Completed responses after availability failures; correctness reported separately"],
                          ["Quota failures (adaptive / fixed)", `${b.summary.adaptive.quota_failures ?? "Unavailable"} / ${b.summary.fixed.quota_failures ?? "Unavailable"}`, "Recorded availability escalations"],
                          ["Adaptive routing correctness", pct(b.summary.adaptive.routing_correctness), `${b.summary.adaptive.routing_evaluated || 0} independently labelled cases`],
                          ["Estimated API cost", `${money(b.summary.adaptive.estimated_cost_usd,undefined,b.exchange_rate)} / ${money(b.summary.fixed.estimated_cost_usd,undefined,b.exchange_rate)}`, b.summary.cost_improvement_pct != null ? `${b.summary.cost_improvement_pct}% savings (negative = regression)` : "Unavailable"],
                          ["Model calls", `${b.summary.adaptive.model_calls} / ${b.summary.fixed.model_calls}`, b.summary.model_call_reduction_pct != null ? `${b.summary.model_call_reduction_pct}% fewer` : "not comparable"],
                          ["Tokens", `${b.summary.adaptive.tokens} / ${b.summary.fixed.tokens}`, b.summary.token_reduction_pct != null ? `${b.summary.token_reduction_pct}% fewer` : "not comparable"],
                          ["Matched successful latency", b.summary.matched_latency_ms ? `${ms(b.summary.matched_latency_ms.adaptive)} / ${ms(b.summary.matched_latency_ms.fixed)}` : "—", b.summary.latency_improvement_pct_matched != null ? `${b.summary.latency_improvement_pct_matched}% on ${b.summary.matched_successful_cases} matched cases` : b.summary.latency_note || "not comparable"],
                        ].map(([l, v, s]) => (
                          <div className="metric" key={l}>
                            <div><span>{l}</span></div>
                            <strong>{v}</strong>
                            <small>{s}</small>
                          </div>
                        ))}
                      </div>
                      {b.summary.sample_size_warning && <p className="termination"><Info size={15} /> {b.summary.sample_size_warning}</p>}
                      <BenchmarkLatencyGraph run={b} runs={benchmarks.data||[]} dataset={bench.dataset}/>
                      <div className="table-wrap benchmark-comparison" tabIndex={0} role="region" aria-label="Adaptive versus fixed comparison">
                        <table>
                          <colgroup><col style={{width:'34%'}}/><col style={{width:'33%'}}/><col style={{width:'33%'}}/></colgroup>
                          <thead>
                            <tr>
                              <th>Metric</th>
                              <th>Adaptive</th>
                              <th>Fixed</th>
                            </tr>
                          </thead>
                          <tbody>
                            {Object.keys(b.summary.adaptive).map((k) => (
                              <tr key={k}>
                                <td>{k === "estimated_cost_usd" ? `Estimated API cost (${currency.currency})` : k.replaceAll("_", " ")}</td>
                                <td>{k === "estimated_cost_usd" ? money(b.summary.adaptive[k],undefined,b.exchange_rate) : String(b.summary.adaptive[k] ?? "Unavailable")}</td>
                                <td>{k === "estimated_cost_usd" ? money(b.summary.fixed?.[k],undefined,b.exchange_rate) : String(b.summary.fixed?.[k] ?? "Unavailable")}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <p>{(b.rows||[]).filter(removedImageCase).length} removed image executions excluded from current metrics. Historical rows remain below; audio cases are retained.{(b.rows||[]).some(removedImageCase) && b.summary?.excluded_image_executions == null && <strong> Backend reload required to apply exclusions to the saved summary.</strong>}</p>
                      <h3>Individual results</h3>
                      <div className="table-wrap individual-results-table" role="region" aria-label="Individual benchmark results" tabIndex={0}>
                        <table>
                          <colgroup>{[150,270,190,350,120,100,210,140,80,110,80].map((width,i)=><col key={i} style={{width:width+"px"}}/>)}</colgroup>
                          <thead>
                            <tr>
                              <th>Case</th>
                              <th>Question</th><th>Expected answer</th><th>Generated answer</th><th>Estimated cost</th>
                              <th>Arm</th>
                              <th>Route</th>
                              <th>Status</th>
                              <th>Correct</th>
                              <th>Latency</th>
                              <th>Calls</th>
                            </tr>
                          </thead>
                          <tbody>
                            {(b.rows || []).map((r: Data, index: number) => (
                              <tr key={r.case_id + r.arm + index} onClick={() => setBenchRow(r)} tabIndex={0}>
                                <td><strong>{r.case_id}</strong><small>{r.category?.replaceAll("_", " ")}</small></td>
                                <td>{r.prompt}</td><td>{expectedAnswer(r.expected_answer,r)}</td><td><Response text={r.answer || ""}/></td><td className="cost-value">{money(r.cost,undefined,b.exchange_rate)}</td>
                                <td>{r.arm}</td>
                                <td>{r.route ? r.route.split(/([-_])/).map((part: string, i: number)=><React.Fragment key={i}>{part}{/[-_]/.test(part)&&<wbr/>}</React.Fragment>) : "—"}</td>
                                <td><span className={"status " + (r.status === "completed" ? "green" : "amber")}>{r.status}</span></td>
                                <td>{r.correct === true ? "✓" : r.correct === false ? "✗" : "—"}</td>
                                <td className="mono">{ms(r.duration_ms)}</td>
                                <td className="mono">{r.model_calls}/{r.tool_calls}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      {benchRow && (
                        <section className="panel node-detail">
                          <div className="panel-heading">
                            <h2>{benchRow.case_id} · {benchRow.arm}</h2>
                            <button aria-label="Close result" onClick={() => setBenchRow(null)}><X size={16} /></button>
                          </div>
                          <p><b>Prompt:</b> {benchRow.prompt}</p>
                          <Response text={benchRow.answer || ""} />
                          <p><b>Grading:</b> {benchRow.grading}</p>
                          {benchRow.error && <p className="termination"><AlertCircle size={15} /> {benchRow.error}</p>}
                          <p><b>Termination:</b> {benchRow.termination}</p>
                        </section>
                      )}
                    </>
                  ) : (
                    <Empty title="No completed executions in this run" detail={b.error || "The run ended before any case executed."} />
                  )}
                </section>
              ))}
              {!benchmark && !benchmarks.data?.length && (
                <section className="panel">
                  <Empty title="Evidence starts with a run" detail="There are no seeded results or assumed savings. Run the smoke dataset first, then the held-out dataset within your quota." />
                </section>
              )}
              </div></div>
            </>
          )}
          {page === "Adaptive Learning" && (
            <>
              <div className="learning-monitor-bar"><span className={"learning-live-indicator "+(learningMonitor.connection === "Live Monitoring" ? "is-live" : "is-disconnected")} role="status"><i/>{learningMonitor.connection}</span><small>{mode === "live" ? "Live" : "Sandbox"} · {providerMode} · {learningMonitor.transport || "Connecting"}</small></div>
              <LearningModelCards model={intentModel.data || {}} routing={lstat} providerMode={providerMode} mode={mode} monitor={learningMonitor.snapshot}/>
              <LearningControls key={mode+providerMode} steps={learningMonitor.snapshot?.steps || {}} mode={mode} providerMode={providerMode} refresh={learningMonitor.refresh}/>
              <LearningEvaluation model={intentModel.data||{}} routing={lstat} steps={learningMonitor.snapshot?.steps||{}}/>
              <section className="panel"><details><summary>Technical details</summary>
                <OfflineCandidateReport candidate={lstat.offline_candidate}/>
                <div className="button-row">
                  <button onClick={() => act(async () => download(`observations-${mode}.json`, withCurrencyReport(await api("/learning/observations?mode=" + mode))))}><Download size={15} /> Export observations</button>
                  {lstat.active && lstat.candidate && <button onClick={() => download(`policy-comparison-${mode}.json`, { active: lstat.active.validation, candidate: lstat.candidate.validation, heldout: lstat.candidate.heldout })}>Compare policies</button>}
                  {!confirmReset ? (
                    <button className="danger" onClick={() => setConfirmReset(true)}>Reset observations…</button>
                  ) : (
                    <button className="danger" onClick={() => act(async () => { await api("/learning?mode=" + mode + "&confirm=true", undefined, "DELETE"); setConfirmReset(false); await learning.refetch(); setNotice(`${mode} observations deleted`); })}>Confirm: delete all {mode} observations</button>
                  )}
                </div>
                  {lstat.active && <button onClick={() => act(async () => { await api("/router-policy?mode=" + mode, undefined, "DELETE"); await learningMonitor.refresh(); })}>Deactivate policy</button>}
                  <pre>{JSON.stringify({ intent: intentModel.data, routing: lstat }, null, 2)}</pre></details></section>
              <section className="panel"><details><summary>Observed route performance</summary>
                <div className="panel-heading">
                  <h2>Observed route performance</h2>
                  <Tag tone="neutral">{(learning.data || []).reduce((s: number, r: Data) => s + r.samples, 0)} OBSERVATIONS</Tag>
                </div>
                {learning.data?.length ? (
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Intent group</th>
                          <th>Route family</th>
                          <th>Samples</th>
                          <th>Successes</th>
                          <th>Provider / tool failures</th>
                          <th>Smoothed success</th>
                          <th>Success latency</th>
                        </tr>
                      </thead>
                      <tbody>
                        {learning.data.map((r: Data) => (
                          <tr key={r.intent_group + r.route_family}>
                            <td>{r.intent_group}</td>
                            <td>{r.route_family || "planner"}</td>
                            <td>{r.samples}</td>
                            <td>{r.successes}</td>
                            <td>{r.provider_failures} / {r.tool_or_planner}</td>
                            <td>{pct(r.smoothed_success)}</td>
                            <td>{ms(r.success_latency_ms)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <Empty title="A policy that learns from evidence" detail={lstat.legacy ? `${lstat.legacy.rows} legacy v0.2 observations are retained but excluded: ${lstat.legacy.reason}.` : "Execution outcomes are recorded per intent group and route family. Live and sandbox memory stay separate."} />
                )}
              </details></section>
            </>
          )}
          {page === "Settings" && settingsDraft && (
            <div className="settings-grid">
              <section className="panel">
                <h2>Inference defaults</h2>
                <p>Persisted on the server; used for new requests after refresh and restart.</p>
                <label title={TIPS.profile}>
                  Default optimization
                  <select value={settingsDraft.profile} onChange={(e) => setSettingsDraft({ ...settingsDraft, profile: e.target.value })}>
                    {["auto", "economy", "speed", "accuracy"].map((p) => <option key={p}>{p}</option>)}
                  </select>
                </label>
                <div className="two-grid">
                  <label>Local model memory estimate cap (MB)<input type="number" min="128" max="32768" value={settingsDraft.memory_mb??""} onChange={e=>setSettingsDraft({...settingsDraft,memory_mb:e.target.value===""?null:Number(e.target.value)})}/></label>
                  <label title={TIPS.threshold}>Confidence threshold<input type="number" min=".1" max=".99" step=".01" value={settingsDraft.threshold} onChange={(e) => setSettingsDraft({ ...settingsDraft, threshold: Number(e.target.value) })} /></label>
                  <label title={TIPS.calls}>Max model calls<input type="number" min="0" max="20" value={settingsDraft.model_calls} onChange={(e) => setSettingsDraft({ ...settingsDraft, model_calls: Number(e.target.value) })} /></label>
                  <label title={TIPS.deadline}>Max duration (s)<input type="number" min="1" max="300" value={settingsDraft.seconds} onChange={(e) => setSettingsDraft({ ...settingsDraft, seconds: Number(e.target.value) })} /></label>
                  <label title={TIPS.escalations}>Max escalations<input type="number" min="0" max="4" value={settingsDraft.escalations} onChange={(e) => setSettingsDraft({ ...settingsDraft, escalations: Number(e.target.value) })} /></label>
                  <label title={TIPS.cost}>Monetary cap ({currency.currency})<BudgetInput valueUsd={settingsDraft.max_cost} onChangeUsd={(value) => setSettingsDraft({ ...settingsDraft,max_cost:value === ""?null:Number(value)})} /></label>
                  <label>Retention (days)<input type="number" min="1" max="3650" value={settingsDraft.retention_days} onChange={(e) => setSettingsDraft({ ...settingsDraft, retention_days: Number(e.target.value) })} /></label>
                </div>
                <label title="Validated: a fitted policy is used only after it passes validation and is activated. Heuristic: ignore learned policies.">
                  Routing policy
                  <select value={settingsDraft.policy} onChange={(e) => setSettingsDraft({ ...settingsDraft, policy: e.target.value })}>
                    <option value="validated">Validated policy only</option>
                    <option value="heuristic">Heuristic priors only</option>
                  </select>
                </label>
                <label>
                  Default execution mode
                  <select value={settingsDraft.mode} onChange={(e) => setSettingsDraft({ ...settingsDraft, mode: e.target.value })}>
                    <option value="live">Live</option>
                    <option value="sandbox">Sandbox</option>
                  </select>
                </label>
                <label className="checkbox">
                  <input type="checkbox" checked={!!settingsDraft.adaptive_learning} onChange={(e) => setSettingsDraft({ ...settingsDraft, adaptive_learning: e.target.checked })} />
                  Record execution observations for adaptive learning
                </label>
                <button
                  className="primary"
                  onClick={() =>
                    act(async () => {
                      const { profile: p, threshold: th, model_calls, seconds: sec, escalations: esc, max_cost, memory_mb, retention_days, policy, mode: md, adaptive_learning } = settingsDraft;
                      await api("/settings", { profile: p, threshold: th, model_calls, seconds: sec, escalations: esc, max_cost, memory_mb, retention_days, policy, mode: md, adaptive_learning }, "PATCH");
                      await settings.refetch();
                      setNotice("Defaults saved");
                    })
                  }
                >
                  Save defaults
                </button>
                <div className="section-line" />
                <h2>Appearance</h2>
                <div className="button-row">
                  <button className={theme === "dark" ? "selected" : ""} onClick={() => updateTheme("dark")}><Moon size={16} />Dark</button>
                  <button className={theme === "light" ? "selected" : ""} onClick={() => updateTheme("light")}><Sun size={16} />Light</button>
                </div>
              </section>
              <section className="panel">
                <h2>Provider & access</h2>
                <p>Gemini credentials and model IDs live only in the server .env. Use Model Registry → Reload .env after editing.</p>
                <div className="key-value"><span>API key</span><b>{providerStatus.data?.key_configured ? "configured · " + providerStatus.data.key_fingerprint : "not configured"}</b></div>
                {(providerStatus.data?.models || []).map((x: Data) => (
                  <div className="key-value" key={x.tier}>
                    <span>{x.tier}</span>
                    <code>{x.model || "Not configured"}{x.fallbacks?.length ? " → " + x.fallbacks.join(", ") : ""}</code>
                  </div>
                ))}
                <label>
                  Local access token
                  <input type="password" autoComplete="off" placeholder="NEUROROUTE_ACCESS_TOKEN, if configured" onChange={(e) => { sessionStorage.setItem("nr-token", e.target.value); queryClient.invalidateQueries(); }} />
                </label>
                <small>Stored in this browser tab’s session storage only. Required if server access protection is enabled.</small>
                <div className="section-line" />
                <h2>Storage & privacy</h2>
                <p>Single-user local workspace. Documents, uploads and traces persist in SQLite. Traces older than the retention period are deleted at backend start. Live requests transmit selected content to Google.</p>
                {!confirmPurge ? (
                  <button className="danger" onClick={() => setConfirmPurge(true)}><Trash2 size={16} />Erase local data…</button>
                ) : (
                  <button
                    className="danger"
                    onClick={() =>
                      act(async () => {
                        await api("/data/purge?confirm=true", {});
                        setConfirmPurge(false);
                        setSelectedDocs([]);
                        setAttachments([]);
                        setRun(null);
                        setPlan(null);
                        setBenchmark(null);
                        await queryClient.invalidateQueries();
                        setNotice("Local data erased");
                      })
                    }
                  >
                    <Trash2 size={16} />Confirm: erase traces, documents, observations, benchmarks
                  </button>
                )}
              </section>
            </div>
          )}
          {page === "Documentation" && (
            <section className="panel prose">
              <Tag>ENGINEERING / 0.3.0</Tag>
              <h2>Adaptive inference, made observable.</h2>
              <p>CognixRoute designs a computational graph per request. Deterministic work never needs an LLM; open-ended language goes to the cheapest model whose expected quality fits; evidence and high-risk tasks get verification.</p>
              <div className="architecture-line">Input → Intent &amp; complexity (rules + trained classifier) → Candidate DAGs → Hard constraints → Utility under profile → Execution → Confidence check → Classified failure → Re-plan / Terminate</div>
              <h3>Components</h3>
              <p>Light, medium, advanced and verifier Gemini tiers (quota tracked per actual model ID, 429-aware failover); local calculator (arithmetic, scientific, finance, statistics, algebra), unit converter, hybrid retriever, CSV analyser and metadata extractor, each functionally self-tested.</p>
              <h3>Confidence</h3>
              <p>Task-specific: deterministic recomputation, unit round-trips, citation and numeric grounding against retrieved evidence, cross-model verification. Scores are labelled by kind and are not probabilities unless calibration passes on held-out data.</p>
              <h3>Live and sandbox</h3>
              <p>Live uses configured Gemini APIs and real tools. Sandbox uses labelled fixtures and simulated faults; its traces, benchmarks, observations and policies are stored separately.</p>
              <h3>Project documents</h3>
              <p>docs/ARCHITECTURE.md, docs/ROOT_CAUSE_ANALYSIS.md, docs/MANUAL_TEST_GUIDE.md, docs/TRAINING_AND_EVALUATION.md, docs/BENCHMARK_METHODOLOGY.md, docs/FINAL_VALIDATION_REPORT.md, docs/DEMO_SCRIPT.md, docs/TECHNICAL_VIVA.md.</p>
              <p>Hackathon: SpectoV National Hackathon 2026 · AI track · SNH-AI-02. Original application, AI-assisted development. No affiliation with model providers or organizers.</p>
              <a href="https://snh.hiringspectov.com/tracks/ai/" target="_blank" rel="noreferrer">
                Official challenge <ExternalLink size={14} />
              </a>
            </section>
          )}
          <footer>
            <span>
              <Network size={13} />
              CognixRoute · Self-Optimizing Adaptive AI Inference Architecture
            </span>
            <span>
              SNH’26 / SNH-AI-02 <span className="footer-divider">|</span>
              Intelligence, Routed Intelligently.
            </span>
          </footer>
        </main>
      </div>
    </div>
  );
}
function WorkspaceSession({user,signOut,startGoogleLogin}:{user:AuthUser|null;signOut:()=>Promise<void>;startGoogleLogin:(rememberMe?:boolean)=>void}) {
  const [ready,setReady]=useState(false);
  useEffect(()=>{let live=true;void queryClient.cancelQueries().then(()=>{queryClient.clear();if(live)setReady(true);});return()=>{live=false;queryClient.clear();};},[]);
  if(!ready)return <div className="cr-auth-shell cr-auth-loading" role="status">Restoring CognixRoute workspace…</div>;
  return <App key={user?.id} authUser={user} onConnectGoogle={()=>startGoogleLogin(true)} onSignOut={async()=>{await signOut();await queryClient.cancelQueries();queryClient.clear();}}/>;
}
function RootAuthApp() {
  return <AuthProvider><AuthGate>{({user,signOut,startGoogleLogin})=><WorkspaceSession key={user?.id || "anonymous"} user={user} signOut={signOut} startGoogleLogin={startGoogleLogin}/>}</AuthGate></AuthProvider>;
}
createRoot(document.getElementById("root")!).render(
  <React.StrictMode><QueryClientProvider client={queryClient}><RootAuthApp /></QueryClientProvider></React.StrictMode>,
);
export { App, Graph, RootAuthApp };
