"""Capability-first, availability-aware, budget-aware computational graph planner.

For each request: required capabilities -> candidate graphs built from building
blocks -> hard feasibility checks (availability, modality, verification, budgets,
monetary cap) with explicit rejection reasons -> utility scoring under the
optimisation profile (+ validated learned policy) -> best feasible graph.

Graphs need not contain an LLM: deterministic tasks get local-only graphs.
"""

import math
import os
import re
import time

from . import providers, storage
from .schemas import Node, Plan

LLM_TIERS = ["light", "medium", "advanced"]
TOOLS = ["calculator", "conversion", "retriever", "csv", "metadata"]
COMPONENTS = LLM_TIERS + ["verifier"] + TOOLS
TOOL_OPS = {"compute", "convert", "retrieve", "csv_analyze", "metadata", "chart_compute", "audio_compute", "transcribe_local"}
PROFILE_WEIGHTS = {  # quality, cost, latency, reliability-risk
    "auto": (0.55, 0.15, 0.15, 0.15),
    "economy": (0.35, 0.45, 0.10, 0.10),
    "speed": (0.35, 0.10, 0.45, 0.10),
    "accuracy": (0.80, 0.03, 0.03, 0.14),
}
WEIGHTS = PROFILE_WEIGHTS  # backwards-compatible name
PRIOR_LATENCY = {"light": 1500, "medium": 2200, "advanced": 5000, "local": 4, "retrieve": 20}
RELATIVE_COST = {"light": 0.25, "medium": 0.5, "advanced": 1.0}
QUALITY = {
    "simple_text": {"light": 0.86, "medium": 0.89, "advanced": 0.92},
    "text": {"light": 0.72, "medium": 0.82, "advanced": 0.90},
    "reasoning": {"light": 0.50, "medium": 0.70, "advanced": 0.88},
    "document": {"light": 0.80, "medium": 0.86, "advanced": 0.90, "local": 0.66},
    "document_calc": {"light": 0.85, "medium": 0.87, "advanced": 0.89, "local": 0.92},
    "vision": {"light": 0.70, "medium": 0.78, "advanced": 0.86},
    "audio": {"light": 0.72, "medium": 0.80, "advanced": 0.86},
    "data": {"local": 0.96, "light": 0.80, "medium": 0.84, "advanced": 0.86},
    "deterministic": {"local": 0.99, "light": 0.85, "medium": 0.88, "advanced": 0.90},
}
OUTPUT_TOKENS = {"simple_text": 160, "text": 512, "reasoning": 1024, "document": 300, "document_calc": 250, "vision": 400,
                 "audio": 400, "data": 300, "deterministic": 250}
MIN_TIER = {"simple": 0, "moderate": 0, "complex": 1}


class NoFeasibleRoute(ValueError):
    def __init__(self, rejected):
        self.rejected = rejected
        uniq = []
        for r in rejected:
            for x in r["rejections"]:
                if x not in uniq:
                    uniq.append(x)
        reasons = "; ".join(uniq[:6])
        super().__init__(f"No feasible route among {len(rejected)} candidate graphs. Reasons: " + (reasons or "no candidate graphs could be generated for this request."))


# ------------------------------------------------------------------ component status
def disabled():
    return set(storage.config("disabled", []) or [])


def tool_health():
    return storage.config("tool_health", {}) or {}


def component_available(comp, mode, excluded_models=()):
    if comp in disabled():
        return False, "disabled by user"
    if comp in TOOLS:
        th = tool_health().get(comp)
        if th is not None and not th.get("ok", True):
            return False, "failed functional self-test"
        return True, "local"
    if mode == "sandbox":
        return True, "sandbox fixture"
    m, reason = model_for(comp, mode, excluded_models)
    return bool(m), reason


def model_for(tier, mode, excluded_models=(), required_modality=None):
    """Primary model for a tier, else its configured fallbacks. Returns (model, note) or (None, reason)."""
    if mode == "sandbox":
        m = f"sandbox-{tier}"
        return (None, f"{m} excluded after failure") if m in excluded_models else (m, "sandbox fixture")
    if tier in disabled():
        return None, "disabled by user"
    reasons = []
    candidates = [providers.model_id(tier)] + providers.fallback_models(tier)
    if required_modality=="image":
        from . import local_provider
        candidates+=local_provider.mappings("vision")
    checks = (storage.config("component_checks", {}) or {}).get(tier, {})
    def preference(item):
        index,model=item
        checked=checks.get(model,{}).get("ok") and time.time()-checks.get(model,{}).get("at",0)<providers.ROLE_CHECK_TTL and providers.availability(model)[0] and providers.model_health(model)["status"]=="available"
        health=providers.model_health(model) if model else {}
        latency=health.get("median_success_latency_ms")
        cost=providers.estimate_cost(model,256,256) if model else None
        profile=providers.PROFILE.get()
        score=(latency/10000 if latency is not None else 1)+(cost*100 if cost is not None else 1)
        if profile=="economy":score=(cost*1000 if cost is not None else 2)+(latency/50000 if latency is not None else 1)
        if profile=="accuracy":score=index/100 # No independent quality comparison yet; retain configured role priority.
        verified_modality=required_modality is None or required_modality in providers.state(model).get("verified_modalities",[]) if model else required_modality is None
        degraded = health.get("status") in ("circuit_open", "cooldown", "quota_exhausted", "timeout", "unavailable", "auth_error") if model else False
        return (not verified_modality, degraded, not checked, score if checked else index, index)
    ordered = sorted(enumerate(candidates),key=preference)
    for i, m in ordered:
        if required_modality and required_modality not in providers.capabilities(m).get('modalities',[]):
            reasons.append(f"{m}: does not support {required_modality}")
            continue
        if checks.get(m, {}).get("ok") is False:
            reasons.append(f"{m}: {checks[m].get('category', 'functional_failure')} — {checks[m].get('error', 'role validation failed')}; recovery probe pending")
            continue
        if not m:
            continue
        if m in excluded_models:
            reasons.append(f"{m} excluded after failure")
            continue
        ok, why = providers.availability(m)
        if ok:
            return m, ("primary" if i == 0 else "configured fallback")
        reasons.append(f"{m}: {why}")
    return None, "; ".join(reasons) or f"GEMINI_{tier.upper()}_MODEL not configured"


def verifier_model(synth_model, mode, excluded_models=()):
    """Prefer a verifier whose model differs from the synthesis model (independence)."""
    if mode == "sandbox":
        return "sandbox-verifier", True, "sandbox fixture (not independent)"
    if "verifier" in disabled():
        return None, False, "verifier disabled by user"
    candidates = [("verifier", providers.model_id("verifier"))] + [("verifier", m) for m in providers.fallback_models("verifier")]
    candidates += [(t, providers.model_id(t)) for t in ("advanced", "medium", "light")]
    checks=(storage.config("component_checks",{}) or {}).get("verifier",{})
    def priority(item):
        tier,model=item
        h=providers.model_health(model) if model else {}
        check=checks.get(model,{})
        return (model==synth_model,h.get('status')!='available',not check.get('ok'),h.get('median_success_latency_ms') or 10000)
    same = None
    for tier, m in sorted(dict.fromkeys(candidates),key=priority):
        if not m or m in excluded_models or (tier != "verifier" and tier in disabled()):continue
        if checks.get(m,{}).get('ok') is False:continue
        ok,_=providers.availability(m)
        if not ok:continue
        if m!=synth_model:return m,True,"Independent available verifier selected using functional status and measured latency"
        same=same or m
    if same:return same,False,"same model as synthesis: verification is less independent"
    return None,False,"no available verifier model"


def tier_supports(tier, mode, modality, excluded):
    if mode == "sandbox":
        return True
    m, _ = model_for(tier, mode, excluded,required_modality=modality)
    return bool(m) and modality in providers.capabilities(m)["modalities"]


# ------------------------------------------------------------------ policy
def active_policy(mode):
    p = storage.config("router_policy_v3:" + mode)
    if p and p.get("status") == "active" and p.get("mode") == mode and p.get("provider_mode","HYBRID_FREE")==providers.PROVIDER_MODE.get():
        return p
    return None


def policy_quality(policy, group, family):
    if not policy:
        return None
    for row in policy.get("table", []):
        if row["intent_group"] == group and row["route_family"] == family and row["samples"] >= policy.get("min_samples", 5):
            return row
    return None


# ------------------------------------------------------------------ building blocks
class G:
    def __init__(self, req):
        self.nodes, self.req = [], req

    def add(self, id, component, operation, deps=(), kind="internal", model=None, **params):
        self.nodes.append(Node(id=id, component=component, operation=operation, dependencies=list(deps), kind=kind, model=model, provider=providers.provider_name(model) if model and self.req.mode=="live" else "sandbox" if model else "local" if kind=="tool" else "internal",
                               params=params, max_tokens=self.req.budget.output_tokens, timeout=min(45, self.req.budget.seconds)))
        return id


def _det_block(g, a, extract_tier=None, extract_model=None):
    op = a["operation"]
    if a["intent"] == "multi_tool":
        outs = []
        for i, part in enumerate(a["parameters"]["parts"]):
            comp = "conversion" if part["intent"] == "unit_conversion" else "calculator"
            p = g.add(f"parse_{i}", comp, "parse", [], "internal", operation_name=part["operation"], text=part["text"])
            c = g.add(f"compute_{i}", comp, "convert" if comp == "conversion" else "compute", [p], "tool", operation_name=part["operation"], text=part["text"])
            v = g.add(f"verify_{i}", "deterministic-verifier", "verify_numeric", [c], "internal", operation_name=part["operation"])
            outs.append(v)
        return outs
    comp = "conversion" if op in ("unit_conversion", "currency_unsupported") else "calculator"
    if extract_tier:
        p = g.add("extract", extract_tier, "llm_extract", [], "model", extract_model, operation_name=op)
    else:
        p = g.add("parse", comp, "parse", [], "internal", operation_name=op)
    c = g.add("compute", comp, "convert" if comp == "conversion" else "compute", [p], "tool", operation_name=op)
    v = g.add("verify", "deterministic-verifier", "verify_numeric", [c], "internal", operation_name=op)
    return [v]


def build_candidates(req, a, hints, ctx):
    mode = req.mode
    ex = set(hints.get("exclude_models", []))
    group = a["group"]
    cands = []  # (id, family, graph, meta)
    if a["intent"]=="unsupported_current":
        g=G(req);g.add("compose","composer","disclose_current",[])
        return [("unsupported-current","local",g,{"tier":None})]

    def new(id, family, tier=None, **meta):
        return id, family, G(req), {"tier": tier, **meta}

    if hints.get("verify_existing"):
        saved=hints["verify_existing"]
        vm,independent,note=verifier_model(saved["source_model"],mode,ex)
        g=G(req)
        source=g.add("synthesis","composer","reuse_response",[],"internal",text=saved["text"],source_model=saved["source_model"])
        checked=g.add("verification","verifier","verify_model",[source],"model",vm)
        g.add("compose","composer","compose",[checked])
        return [("verify-existing","llm:verify-existing",g,{"tier":"light","verify":True,"independent":independent,"verifier_model":vm,"verifier_note":note})]

    tiers = LLM_TIERS[MIN_TIER.get(a["complexity"], 0):]
    if hints.get("min_tier"):
        tiers = [t for t in tiers if LLM_TIERS.index(t) >= LLM_TIERS.index(hints["min_tier"])] or ["advanced"]
    if a["risk"] == "high":
        tiers = ["advanced", "medium"]

    intent = a["intent"]
    if intent=="coding" and a["complexity"]=="complex" and model_for("advanced",mode,ex)[0]:
        tiers=["advanced"]
    if group == "deterministic":
        unparsed = a["parameters"].get("parsed") is False and not a["parameters"].get("missing")
        if not unparsed and not hints.get("force_llm_extraction"):
            id, fam, g, m = new("local-deterministic", "local")
            deps = _det_block(g, a)
            g.add("compose", "composer", "compose", deps)
            cands.append((id, fam, g, m))
        if (unparsed or hints.get("force_llm_extraction")) and intent != "multi_tool":
            for t in ("light", "medium"):
                model, why = model_for(t, mode, ex)
                id, fam, g, m = new(f"llm-extract:{t}+local", f"extract:{t}", t, model=model, model_reason=why)
                deps = _det_block(g, a, t, model)
                g.add("compose", "composer", "compose", deps)
                cands.append((id, fam, g, m))
    elif intent == "csv_analysis":
        id, fam, g, m = new("local-csv", "local")
        c = g.add("csv", "csv", "csv_analyze", [], "tool")
        v = g.add("verify", "deterministic-verifier", "verify_csv", [c])
        g.add("compose", "composer", "compose", [v])
        cands.append((id, fam, g, m))
    elif intent == "metadata":
        id, fam, g, m = new("local-metadata", "local")
        c = g.add("metadata", "metadata", "metadata", [], "tool")
        g.add("compose", "composer", "compose", [c])
        cands.append((id, fam, g, m))
    elif group in ("document", "document_calc"):
        k = 8 if hints.get("expand_retrieval") else 5
        if group == "document_calc":
            if not hints.get("force_llm_extraction"):
                id, fam, g, m = new("rag-local-calc", "local")
                r = g.add("retrieve", "retriever", "retrieve", [], "tool", k=k, expanded=bool(hints.get("expand_retrieval")))
                e = g.add("extract", "retriever", "extract_evidence", [r])
                c = g.add("compute", "calculator", "compute_evidence", [e], "tool")
                v = g.add("verify", "deterministic-verifier", "verify_numeric", [c], operation_name="evidence")
                ve = g.add("verify_sources", "deterministic-verifier", "verify_evidence", [v, r])
                g.add("compose", "composer", "compose", [ve])
                cands.append((id, fam, g, m))
            for t in ("light", "medium"):
                model, why = model_for(t, mode, ex)
                id, fam, g, m = new(f"rag-llm-extract:{t}", f"extract:{t}", t, model=model, model_reason=why)
                r = g.add("retrieve", "retriever", "retrieve", [], "tool", k=k, expanded=bool(hints.get("expand_retrieval")))
                e = g.add("extract", t, "llm_extract_evidence", [r], "model", model)
                c = g.add("compute", "calculator", "compute_evidence", [e], "tool")
                v = g.add("verify", "deterministic-verifier", "verify_numeric", [c], operation_name="evidence")
                ve = g.add("verify_sources", "deterministic-verifier", "verify_evidence", [v, r])
                g.add("compose", "composer", "compose", [ve])
                cands.append((id, fam, g, m))
        else:
            focused_comparison=intent=="document_comparison" and bool(re.search(r'\b(periods?|limits?|rates?|amounts?|retention|allowance|thresholds?|dates?)\b',req.prompt,re.I)) and not hints.get("force_model_comparison")
            if focused_comparison:
                id,fam,g,m=new("rag-local-field-comparison","local")
                retrieved=g.add("retrieve","retriever","retrieve_all",[],"tool",k=12)
                answer=g.add("answer","composer","compare_numeric_fields",[retrieved])
                checked=g.add("verify_sources","deterministic-verifier","verify_evidence",[answer,retrieved])
                g.add("compose","composer","compose",[checked])
                return [(id,fam,g,m)]
            if intent == "document_qa":
                id, fam, g, m = new("rag-local-extractive", "local")
                r = g.add("retrieve", "retriever", "retrieve", [], "tool", k=k, expanded=bool(hints.get("expand_retrieval")))
                e = g.add("answer", "composer", "evidence_answer", [r])
                ve = g.add("verify_sources", "deterministic-verifier", "verify_evidence", [e, r])
                g.add("compose", "composer", "compose", [ve])
                cands.append((id, fam, g, m))
            for t in tiers:
                model, why = model_for(t, mode, ex)
                for verify in ((True,) if hints.get("force_verification") else (False, True)):
                    vid = f"rag:{t}" + ("+verify" if verify else "")
                    id, fam, g, m = new(vid, f"rag:{t}" + ("+v" if verify else ""), t, model=model, model_reason=why, verify=verify)
                    r = g.add("retrieve", "retriever", "retrieve_all" if intent != "document_qa" else "retrieve", [], "tool", k=12 if intent != "document_qa" else k)
                    s = g.add("synthesis", t, "synthesize", [r], "model", model, purpose="document")
                    ve = g.add("verify_sources", "deterministic-verifier", "verify_evidence", [s, r])
                    last = ve
                    if verify:
                        vm, indep, note = verifier_model(model, mode, ex)
                        m.update(verifier_model=vm, independent=indep, verifier_note=note)
                        last = g.add("verification", "verifier", "verify_model", [ve, s, r], "model", vm)
                    g.add("compose", "composer", "compose", [last])
                    cands.append((id, fam, g, m))
    elif group == "audio":
        needs_audio_qa = bool(re.search(r"\b(count|how many|summarize|explain|question)\b", req.prompt.lower()))
        use_whisper_direct = group=="audio" and intent=="audio_transcription" and "math" not in a["capabilities"] and not needs_audio_qa and req.provider_mode!="GEMINI_ONLY" and mode=="live"
        if use_whisper_direct:
            from .local_audio import installed
            if installed():
                id,fam,g,m=new("audio:local-whisper","local-audio")
                speech=g.add("audio","local-audio","transcribe_local",[],"tool",logical_capability="speech_transcription")
                g.nodes[-1].timeout=min(120,req.budget.seconds)
                g.add("compose","composer","compose",[speech])
                cands.append((id,fam,g,m))
        modality = "audio"
        for t in LLM_TIERS:
            model, why = model_for(t, mode, ex,required_modality=modality)
            if use_whisper_direct and model and model.startswith('ollama:'):
                from .local_audio import installed
                if installed():continue  # Ollama would only restate the same local Whisper transcript.
            id, fam, g, m = new(f"{group}:{t}", f"{group}:{t}", t, model=model, model_reason=why, modality=modality)
            if group == "audio" and "math" in a["capabilities"]:
                v=g.add("audio",t,"audio_extract",[],"model",model,logical_capability="audio_transcription")
                c=g.add("compute","calculator","audio_compute",[v],"tool")
                vv=g.add("verify","deterministic-verifier","verify_numeric",[c],operation_name="audio")
                g.add("compose","composer","compose",[vv])
            else:
                v = g.add(group, t, "audio", [], "model", model, logical_capability=intent)
                g.add("compose", "composer", "compose", [v])
            cands.append((id, fam, g, m))
    else:
        if intent == "ambiguous":
            id, fam, g, m = new("clarify", "local")
            g.add("compose", "composer", "clarify", [])
            cands.append((id, fam, g, m))
            return cands
        purpose = {"reasoning": "reasoning", "simple_text": "factual"}.get(group, "explanation")
        purpose = {"coding": "coding", "high_risk": "high_risk", "unsupported_current": "unsupported_current", "summarization": "summarization",
                   "translation": "translation", "conversation": "default"}.get(intent, purpose)
        for t in tiers:
            model, why = model_for(t, mode, ex)
            for verify in (False, True):
                id, fam, g, m = new(f"llm:{t}" + ("+verify" if verify else ""), f"llm:{t}" + ("+v" if verify else ""), t,
                                    model=model, model_reason=why, verify=verify)
                s = g.add("synthesis", t, "synthesize", [], "model", model, purpose=purpose)
                last = s
                if verify:
                    vm, indep, note = verifier_model(model, mode, ex)
                    m.update(verifier_model=vm, independent=indep, verifier_note=note)
                    last = g.add("verification", "verifier", "verify_model", [s], "model", vm)
                g.add("compose", "composer", "compose", [last])
                cands.append((id, fam, g, m))
    return cands


# ------------------------------------------------------------------ evaluation of candidates
def _path_latency(nodes, lat_of):
    finish = {}
    for n in nodes:  # nodes are appended in dependency order
        finish[n.id] = max([finish[d] for d in n.dependencies] or [0]) + lat_of(n)
    return max(finish.values() or [0])


def _model_latency(model, tier):
    if model and not model.startswith("sandbox"):
        h = providers.state(model).get("success_latency_ms") or []
        if len(h) >= 3:
            return sorted(h)[len(h) // 2]
        if model.startswith("ollama:"):
            from . import local_provider
            return local_provider.estimated_latency_ms(model, PRIOR_LATENCY.get(tier, 2500))
    return PRIOR_LATENCY.get(tier, 2500)


def _tier_of(model):
    for t in LLM_TIERS:
        if providers.model_id(t) == model:
            return t
    return "medium"


def evaluate(req, a, cands, hints, ctx):
    mode = req.mode
    ex = set(hints.get("exclude_models", []))
    group = a["group"]
    policy = active_policy(mode) if ctx.get("use_policy", True) and storage.settings().get("policy") == "validated" else None
    budget = req.budget
    est_in = len(req.prompt) // 4 + 120 + (700 if group in ("document", "document_calc") else 0) + (350 if group == "data" else 0)
    est_out = OUTPUT_TOKENS.get(group, 400)
    plans, rejected = [], []
    for id, fam, g, meta in cands:
        rej = []
        nodes = g.nodes
        model_nodes = [n for n in nodes if n.kind == "model"]
        tool_nodes = [n for n in nodes if n.operation in TOOL_OPS or n.operation in ("retrieve_all", "compute_evidence")]
        for n in nodes:
            if n.component in COMPONENTS and n.component != "verifier":
                ok, why = component_available(n.component, mode, ex)
                if not ok:
                    rej.append(f"{n.component} unavailable ({why})")
            if n.kind == "model" and not n.model and not any(r.startswith(f"{n.component} unavailable") for r in rej):
                rej.append(f"{n.component}: no available model ({meta.get('model_reason') if n.component != 'verifier' else meta.get('verifier_note')})")
        if meta.get("modality") and not tier_supports(meta["tier"], mode, meta["modality"], ex):
            rej.append(f"{meta['tier']} model does not declare {meta['modality']} support")
        if a["risk"] == "high" and not meta.get("verify") and model_nodes:
            rej.append("high-risk request requires model verification")
        if a["verification"] == "evidence" and model_nodes and not any(n.operation == "verify_evidence" for n in nodes):
            rej.append("document answer requires source verification")
        if budget.memory_mb is not None:
            from . import local_provider
            for n in model_nodes:
                if (n.model or '').startswith('ollama:') and local_provider.CACHE['models'].get(n.model.removeprefix('ollama:'),{}).get('size',0)*1.25>budget.memory_mb*1024**2:
                    rej.append('local model exceeds conservative execution memory estimate cap')
        mc = len(model_nodes)
        tc = len(tool_nodes)
        if mc > budget.model_calls:
            rej.append(f"needs {mc} model calls > budget {budget.model_calls}")
        if tc > budget.tool_calls:
            rej.append(f"needs {tc} tool calls > budget {budget.tool_calls}")
        # Cost
        costs, unknown = [], False
        for n in model_nodes:
            if mode == "sandbox":
                continue
            inp = est_in + (est_out if n.operation == "verify_model" else 0)
            out = 200 if n.operation in ("verify_model", "llm_extract", "llm_extract_evidence") else est_out
            c = providers.estimate_cost(n.model, inp, out) if n.model else None
            if c is None:
                unknown = True
            else:
                costs.append(c)
        cost = None if (unknown or mode == "sandbox") else round(sum(costs), 8)
        if not model_nodes:
            cost = 0.0
        cost_status = "zero external charge (local tools)" if not model_nodes else ("sandbox (no charge)" if mode == "sandbox" else
                      "estimated list price" if cost is not None else "unavailable: no sourced price for a model in this route")
        if budget.max_cost is not None and model_nodes and mode != "sandbox":
            if cost is None:
                rej.append("monetary cap set but route cost cannot be estimated from sourced pricing")
            elif cost > budget.max_cost:
                rej.append(f"estimated ${cost:.6f} exceeds cap ${budget.max_cost}")
        # Latency
        def lat(n):
            if n.kind == "model":
                return _model_latency(n.model, n.component if n.component in LLM_TIERS else _tier_of(n.model))
            if n.operation in ("retrieve", "retrieve_all"):
                return PRIOR_LATENCY["retrieve"]
            return PRIOR_LATENCY["local"]
        latency = _path_latency(nodes, lat)
        if latency > budget.seconds * 1000:
            rej.append(f"predicted {latency/1000:.1f}s exceeds {budget.seconds:.0f}s deadline")
        # Quality and reliability
        tier = meta.get("tier")
        qkey = "local" if fam == "local" else tier
        q = QUALITY.get(group, QUALITY["text"]).get(qkey, 0.6)
        if group == "deterministic" and fam.startswith("extract"):
            q = QUALITY["deterministic"][tier] - 0.02
        if a["intent"] == "document_qa" and fam == "local" and not hints.get("force_verification"):
            q = 0.88
        if a["intent"] in ("document_summary", "document_comparison") and fam == "local":
            q = 0.35
        if a["intent"] == "ambiguous":
            q = 0.7 if id == "clarify" else 0.5
        if meta.get("verify"):
            q += (0.06 if group == "reasoning" else 0.04) if meta.get("independent") else 0.02
        prow = policy_quality(policy, group, fam)
        source = "prior"
        if prow:
            q = 0.5 * q + 0.5 * prow["smoothed_success"]
            source = f"learned policy ({prow['samples']} obs)"
        rel = 1.0
        for n in model_nodes:
            if n.model and mode == "live":
                h = providers.state(n.model)
                tot = h["success_count"] + h["failure_count"]
                rel *= (h["success_count"] + 4) / (tot + 4)
        if prow and prow.get("reliability") is not None:
            rel = 0.5 * rel + 0.5 * prow["reliability"]
        if prow and (not model_nodes or {n.model for n in model_nodes}.issubset(set(prow.get('observed_models',[])))):
            if prow.get('success_latency_ms') is not None:latency=.5*latency+.5*prow['success_latency_ms']
            if cost is not None and prow.get('mean_cost_usd') is not None:cost=.5*cost+.5*prow['mean_cost_usd']
        q = min(q, 0.995)
        from .performance import predict as performance_predict
        meta["learned_performance"]=performance_predict(a,fam,mode)
        plans.append({"id": id, "family": fam, "graph": g, "meta": meta, "rejections": rej, "quality": round(q, 4), "latency": latency,
                      "cost": cost, "cost_status": cost_status, "reliability": round(rel, 4), "model_calls": mc, "tool_calls": tc,
                      "quality_source": source})
    # Utility under profile weights. Normalise cost across known-cost candidates; fall back to relative tier cost.
    w = weights_for(req)
    known = [p["cost"] for p in plans if p["cost"] is not None]
    max_cost = max(known) if known and max(known) > 0 else None
    for p in plans:
        if p["cost"] is not None and max_cost:
            cn = p["cost"] / max_cost
        elif p["model_calls"] == 0:
            cn = 0.0
        else:
            cn = sum(RELATIVE_COST.get(n.component, 0.5) for n in p["graph"].nodes if n.kind == "model") / 2
        ln = math.log1p(p["latency"] / 1000) / math.log1p(60)
        p["utility"] = round(w[0] * p["quality"] - w[1] * cn - w[2] * ln - w[3] * (1 - p["reliability"]), 5)
        p["cost_norm"], p["latency_norm"] = round(cn, 4), round(ln, 4)
    feasible = sorted([p for p in plans if not p["rejections"]], key=lambda p: -p["utility"])
    rejected = [p for p in plans if p["rejections"]]
    return feasible, rejected, w


def weights_for(req):
    if req.profile == "custom":
        raw = {k: max(0.0, float(req.weights.get(k, 0))) for k in ("quality", "cost", "latency", "risk")}
        total = sum(raw.values()) or 1
        return tuple(raw[k] / total for k in ("quality", "cost", "latency", "risk"))
    return PROFILE_WEIGHTS[req.profile]


def to_plan(p, a, w, req, chosen=False, reason=None):
    meta = p["meta"]
    rationale = (
        f"{p['id']}: expected quality {p['quality']:.2f} ({p['quality_source']}), predicted {p['latency']/1000:.2f}s, "
        f"{p['model_calls']} model / {p['tool_calls']} tool calls, cost {p['cost_status']}. Utility {p['utility']:.3f} under "
        f"{req.profile} weights (q={w[0]:.2f}, c={w[1]:.2f}, l={w[2]:.2f}, r={w[3]:.2f})."
    )
    if meta.get("verifier_note"):
        rationale += " Verifier: " + meta["verifier_note"] + "."
    return Plan(id=p["id"], family=p["family"], nodes=p["graph"].nodes, score=p["utility"], predicted_latency_ms=round(p["latency"], 1),
                expected_quality=p["quality"], expected_cost=p["cost"], cost_status=p["cost_status"], reliability=p["reliability"],
                model_calls=p["model_calls"], tool_calls=p["tool_calls"], rationale=rationale, rejections=p["rejections"],
                not_selected_reason=reason, independent_verifier=meta.get("independent"), learned_performance=meta.get("learned_performance"))


def plan(req, a, hints=None, ctx=None):
    if a.get("group")=="vision":
        raise NoFeasibleRoute([{"id":"image-inference-removed","rejections":["Image inference has been removed"]}])
    token=providers.PROVIDER_MODE.set(req.provider_mode)
    profile=providers.PROFILE.set(req.profile)
    try:return _plan(req,a,hints,ctx)
    finally:
        providers.PROVIDER_MODE.reset(token)
        providers.PROFILE.reset(profile)


def _plan(req, a, hints=None, ctx=None):
    hints, ctx = hints or {}, ctx or {}
    if req.baseline:
        return baseline_plan(req, a)
    cands = build_candidates(req, a, hints, ctx)
    feasible, rejected, w = evaluate(req, a, cands, hints, ctx)
    if req.candidate and not hints.get("attempt"):
        chosen = next((p for p in feasible if p["id"] == req.candidate), None)
        if not chosen:
            rej = next((p for p in rejected if p["id"] == req.candidate), None)
            raise NoFeasibleRoute([{"id": req.candidate, "rejections": rej["rejections"] if rej else ["route not generated for this request"]}])
    elif not feasible:
        if a.get("complexity") == "complex" and a.get("risk") != "high" and (hints.get("attempt", 0) > 0 or any("deadline" in r for p in rejected for r in p["rejections"])):
            relaxed = {**a, "complexity": "moderate"}
            cands = build_candidates(req, relaxed, hints, ctx)
            feasible, rejected, w = evaluate(req, relaxed, cands, hints, ctx)
        if not feasible:
            raise NoFeasibleRoute([{"id": p["id"], "rejections": p["rejections"]} for p in rejected])
        chosen = feasible[0]
    else:
        chosen = feasible[0]
        if req.routing_mode=="experimental" and not hints.get("attempt"):
            from .experimental_routing import choose
            chosen=choose(a,feasible) or chosen
    alts = []
    for p in feasible:
        if p is chosen:
            continue
        why = []
        if p["quality"] < chosen["quality"]:
            why.append("lower expected quality")
        if p["latency"] > chosen["latency"] * 1.1:
            why.append("slower")
        if (p["cost_norm"] > chosen["cost_norm"]):
            why.append("more expensive")
        if p["reliability"] < chosen["reliability"]:
            why.append("less reliable")
        alts.append(to_plan(p, a, w, req, reason=("lower utility: " + ", ".join(why)) if why else "lower utility under current weights"))
    for p in rejected:
        alts.append(to_plan(p, a, w, req, reason="rejected: " + "; ".join(p["rejections"])))
    return to_plan(chosen, a, w, req, chosen=True), alts


# ------------------------------------------------------------------ fixed baseline
BASELINES = {
    "fixed_light": ("light", False), "fixed_medium": ("medium", False),
    "fixed_advanced": ("advanced", False), "fixed_advanced_verified": ("advanced", True),
    "fixed_local_gemma": ("medium",False),
}


def baseline_model(name,mode):
    if name=="fixed_local_gemma":
        import os
        model="ollama:"+os.getenv("OLLAMA_BASELINE_MODEL","gemma3:4b")
        ok,reason=providers.availability(model)
        return (model,"fixed local Gemma 3 4B") if ok else (None,reason)
    tier=BASELINES.get(name,("medium",False))[0]
    return model_for(tier,mode)


def baseline_plan(req, a):
    """Conventional fixed pipeline: same evidence access (retrieval/CSV/media) then ONE predetermined model, optional fixed verifier."""
    name = req.baseline if isinstance(req.baseline, str) and req.baseline in BASELINES else "fixed_medium"
    tier, verify = BASELINES[name]
    model, why = baseline_model(name, req.mode)
    g = G(req)
    deps = []
    if a["group"] in ("document", "document_calc") or req.document_ids:
        deps.append(g.add("retrieve", "retriever", "retrieve", [], "tool", k=5))
    if "statistics" in a["capabilities"] and a["group"]=="data":
        deps.append(g.add("csv", "csv", "csv_analyze", [], "tool"))
    s = g.add("synthesis", tier, "synthesize", deps, "model", model, purpose="document" if deps and a["group"].startswith("document") else "reasoning" if a["group"]=="reasoning" else "default",
              attach_media=True)
    last = s
    if verify:
        vm, indep, note = verifier_model(model, req.mode)
        last = g.add("verification", "verifier", "verify_model", [s] + deps, "model", vm)
    g.add("compose", "composer", "compose", [last])
    rej = [] if model else [f"baseline model unavailable: {why}"]
    p = Plan(id=name, family="baseline:" + name, nodes=g.nodes, score=0, predicted_latency_ms=PRIOR_LATENCY[tier], expected_quality=0,
             expected_cost=None, cost_status="fixed baseline", rationale=f"Fixed baseline {name}: always {tier} model ({model or 'unavailable'})"
             + (" + fixed verifier" if verify else "") + "; no adaptive routing, no local math tools, no escalation.",
             rejections=rej, model_calls=1 + verify, tool_calls=len(deps))
    if rej:
        raise NoFeasibleRoute([{"id": name, "rejections": rej}])
    return p, []
