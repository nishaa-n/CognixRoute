import {useCurrency} from "./CurrencyControls";
import { money, ms } from './api';
import { verificationLabel } from './Response';
type Data = Record<string, any>;
const labels: Record<string, string> = {
  light: 'Light Language Model', medium: 'Medium Language Model', advanced: 'Advanced Language Model',
  calculator: 'Calculator', conversion: 'Unit Converter', retriever: 'Document Retriever', vision: 'Image Analysis',
  audio: 'Audio Analysis', 'deterministic-verifier': 'Deterministic Verification', verifier: 'Model Verification',
  composer: 'Final Response', csv: 'CSV Analysis', metadata: 'File Information',
  math: 'Mathematical Computation', retrieval: 'Document Retrieval', generation: 'Answer Generation',
  statistics: 'Statistical Analysis', evidence: 'Source Verification', independent_model: 'Independent Model Verification',
  binomial_probability: 'Binomial Probability', factual: 'Factual Question', document_qa: 'Document Question',
  multi_tool: 'Multiple Tools', normal: 'Low', low: 'Low', high: 'High',
};
export function humanLabel(value?: string): string {
  if (!value) return '—';
  if (labels[value]) return labels[value];
  if (value.startsWith('llm:')) return value.slice(4).split('+').map(v => v === 'verify' ? 'Verification' : humanLabel(v)).join(' + ');
  return value.replaceAll('_', ' ').replace(/\b\w/g, s => s.toUpperCase());
}
function selectionExplanation(run: Data | null, nodes: Data[]) {
  if (!nodes.length) return 'Run a question to see its selected pathway.';
  const tools = nodes.filter(n => n.kind === 'tool');
  const models = nodes.filter(n => n.kind === 'model' && n.operation !== 'verify_model');
  if (!models.length && tools.some(n => n.component === 'calculator'))
    return 'Calculator selected because deterministic computation provides an exact result without consuming external AI resources.';
  if (!models.length && nodes.some(n => n.component === 'retriever'))
    return 'Document Retriever selected to answer from the available source material without external AI calls.';
  if (models.length) return `${humanLabel(models[0].component)} selected for this ${run?.analysis?.complexity || 'classified'} request${nodes.some(n => n.component === 'retriever') ? ' using retrieved source material' : ''}.`;
  return 'Local tools selected to process the request without external AI calls.';
}
export function graphHistory(plan: Data | null, run: Data | null) {
  if ((run?.plans?.length || 0) < 2) return plan;
  const plans = [...run!.plans];
  if (plan) plans[plans.length - 1] = plan;
  return {
    id: `${run!.id}-history`,
    nodes: plans.flatMap((p: Data, i: number) => p.nodes.map((n: Data) => ({
      ...n, id: `${i}:${n.id}`, original_id: n.id, attempt: i + 1,
      dependencies: n.dependencies.map((d: string) => `${i}:${d}`),
    }))),
    escalationEdges: plans.slice(1).flatMap((p: Data, i: number) => {
      if (!run?.escalation_log?.some((e: Data) => e.attempt === i + 1 && e.revised_route === p.id)) return [];
      const previous = plans[i].nodes;
      const cause = previous.find((n: Data) => n.status === 'failed') || previous.find((n: Data) => n.operation === 'compose' && n.status === 'completed');
      return cause ? p.nodes.filter((n: Data) => !n.dependencies.length).map((n: Data) => ({source: `${i}:${cause.id}`, target: `${i+1}:${n.id}`, label: `Escalation ${i+1}`})) : [];
    }),
  };
}
export function RouteIntelligence({run, plan, alternatives, running, onExecute}: {
  run: Data | null; plan: Data | null; alternatives: Data[]; running: boolean; onExecute: (id: string) => void;
}) {
  const currency = useCurrency();
  const a = run?.analysis, conf = run?.confidence, nodes = plan?.nodes || [];
  const failed = run?.error?.category === 'failed_verification';
  const rawStatus=run?.verification?.status;
  const status = failed ? 'failed' : conf?.verified===false && ['deterministically_verified','model_verified','evidence_supported'].includes(rawStatus) ? 'unverified' : rawStatus;
  const verified = ['deterministically_verified', 'model_verified', 'evidence_supported'].includes(status);
  const method = status === 'arithmetic_verified' ? 'Media arithmetic checked; extracted values unverified' : status === 'deterministically_verified' ? 'Deterministic tool checks' : status === 'model_verified' ? 'AI model check' : status === 'evidence_supported' ? 'Source checks' : 'No successful independent check';
  const explanation = status === 'incomplete' ? 'The response is incomplete; see execution details.' : failed ? 'The answer did not pass verification.' : status === 'deterministically_verified' ? 'The result passed independent deterministic checks.' : status === 'model_verified' ? 'A model checked the answer. This is not a deterministic guarantee.' : status === 'evidence_supported' ? 'The answer passed checks against retrieved source material.' : 'The answer has not been independently verified.';
  const selected = [...new Set(nodes.filter((n: Data) => n.kind === 'model' || n.kind === 'tool' || n.component === 'retriever').map((n: Data) => humanLabel(n.component)))];
  const metrics = [
    ['Actual response time', run?.duration_ms != null ? ms(run.duration_ms) : '—'],
    ['Estimated API cost', run?.status && run.status !== 'running' ? money(run.cost, run.cost_status) : '—'],
    ['Tokens used', run?.tokens ?? '—'],
    ['Model loading time', run?.provider_executions?.some((item:Data)=>item.load_duration_ms!=null) ? ms(run.provider_executions.reduce((sum:number,item:Data)=>sum+(item.load_duration_ms||0),0)) : '—'],
    ['Actual external API expenditure', run?.models_used?.every((model:string)=>model.startsWith('ollama:')) ? money(0) : 'Unavailable'], ['AI model calls', run?.model_calls ?? '—'],
    ['Tool calls', run?.tool_calls ?? '—'], ['Escalations', run?.escalations ?? '—'],
  ];
  return <aside className="panel inspector route-intelligence">
    <div className="panel-heading"><h2>Route Intelligence</h2></div>
    <div className="route-scroll" tabIndex={0} aria-label="Route intelligence content">
    <section className="inspector-section"><h3>Request Analysis</h3>
      <div className="key-value"><span>Question type</span><b>{humanLabel(a?.intent)}</b></div>
      <div className="key-value"><span>Complexity</span><b>{humanLabel(a?.complexity)}</b></div>
      <div className="key-value"><span>Risk level</span><b>{a ? ({normal:'Low',low:'Low',medium:'Medium',high:'High'} as Record<string,string>)[a.risk] || humanLabel(a.risk) : '—'}</b></div>
      <div className="key-value"><span>Required capabilities</span><b>{a?.capabilities?.map(humanLabel).join(', ') || '—'}</b></div>
    </section>
    <section className="inspector-section"><h3>Selected Pathway</h3><strong>{selected.join(' + ') || 'No pathway selected'}</strong><p>{selectionExplanation(run,nodes)}</p>{run?.escalation_log?.length > 0 && <small>Fallback / escalation history: {run?.escalation_log?.map((e:Data) => `${humanLabel(e.failure_category)} → ${e.decision}`).join("; ")}</small>}</section>
    <section className="inspector-section"><h3>Execution Performance</h3><div className="route-metrics">{metrics.map(([label, value]) => <div className="route-metric" key={label}><span>{label}</span><strong>{value}</strong></div>)}</div><small>API cost is an estimate, not a billing statement.</small></section>
    <section className="inspector-section"><h3>Confidence and Verification</h3>
      <div className="key-value"><span>Execution providers</span><b>{[...new Set(nodes.filter((n:Data)=>n.kind==='model').map((n:Data)=>n.provider ? humanLabel(n.provider) : n.model?.startsWith('ollama:')?'Ollama · local':'Unknown'))].join(' + ') || 'Deterministic local tools'}</b></div>
      <div className="key-value"><span>Actual models</span><b>{[...new Set(nodes.filter((n:Data)=>n.model).map((n:Data)=>n.model))].join(', ') || 'No language model'}</b></div>
      <div className="key-value"><span>Estimated confidence</span><b>{conf?.verified===true && conf?.kind?.startsWith('deterministic proof') ? 'Not applicable (exact verification)' : conf?.calibrated === true && typeof (conf.calibrated_probability ?? conf.score) === 'number' && Number.isFinite(conf.calibrated_probability ?? conf.score) && (conf.calibrated_probability ?? conf.score)>=0 && (conf.calibrated_probability ?? conf.score)<=1 ? `${((conf.calibrated_probability ?? conf.score) * 100).toFixed(2)}%` : 'Unavailable'}</b></div>
      <p className={verified ? 'verification-success' : 'verification-neutral'}>{verificationLabel(status)}</p>
      <div className="key-value"><span>Verification method</span><b>{method}</b></div><p>{explanation}</p>
      {conf && <small>{conf.calibrated ? `Calibrated using evaluation samples; correctness is not guaranteed.${conf.calibration?.plateau ? ' Fitted probability plateau; shared estimates are expected.' : ''}` : conf.kind?.startsWith('deterministic proof') ? 'Exact tool checks passed; this is not a statistical confidence estimate.' : `Calibration unavailable; no numerical correctness probability is claimed.${conf.calibration?.reason ? ' '+conf.calibration.reason : ''}`}</small>}
    </section>
    <details className="advanced-route"><summary>Advanced Technical Details</summary>
      <pre>{JSON.stringify({currency:{selected:currency.currency,usd:run?.cost,inr:run?.cost!=null && currency.fx.rate?run.cost*currency.fx.rate:null,exchange_rate:currency.fx}, analysis:a, optimization_weights:run?.optimization_weights, route:plan, timing:run?.timing, token_breakdown:run?.token_breakdown, provider_attempts:run?.provider_attempts, provider_executions:run?.provider_executions, confidence:conf, verification:run?.verification, escalation_log:run?.escalation_log, plans:run?.plans},null,2)}</pre>
      <h3>Alternative Pathways</h3><small>Raw technical cost fields are USD; displayed estimates use the selected currency and reference rate above.</small><div className="alternatives-scroll">{alternatives.map(c => <div className="alternative" key={c.id}>
        <strong>{humanLabel(c.id)}</strong><small>Route utility: {c.score ?? '—'} · expected quality: {c.expected_quality ?? '—'}</small>
        <small>Predicted latency: {ms(c.predicted_latency_ms)} · estimated cost: {money(c.expected_cost)}</small>
        <p>{c.not_selected_reason}</p><pre>{JSON.stringify(c,null,2)}</pre>
        {!c.rejections?.length && <button disabled={running} onClick={() => onExecute(c.id)}>Execute this route</button>}
      </div>)}</div>
    </details>
    </div>
  </aside>;
}
