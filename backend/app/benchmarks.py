"""Paired adaptive-vs-fixed benchmark with robust correctness evaluation and honest metrics."""

import asyncio
import hashlib
import json
import re
import statistics
import time
import uuid
from pathlib import Path

from . import routing, storage, tools, custom_datasets, currency
from .execution import Execution
from .numparse import normalise, normalise_digits, NUM
from .schemas import Budget, Request

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets" / "evaluation"
SAMPLES = ROOT / "datasets" / "samples"
RUNS = {}
MIME = {".csv": "text/csv", ".png": "image/png", ".jpg": "image/jpeg", ".wav": "audio/wav", ".mp3": "audio/mpeg"}


REMOVED_IMAGE_TERMS = {'image','vision','image_understanding','chart_interpretation','object_detection','image_ocr','ocr'}

def removed_image_case(case):
    """Exclude retired capabilities, never audio or ordinary document retrieval."""
    labels = {str(case.get(k, '')).lower() for k in ('category','intent','intent_category')}
    operations = set((case.get('reference_routing') or {}).get('operations_any', []))
    files = case.get('attachments', [])
    return bool(labels & REMOVED_IMAGE_TERMS or operations & {'vision','vision_extract','object_detect','image_ocr'} or
                any(str(name).lower().split('?')[0].endswith(('.png','.jpg','.jpeg','.webp','.gif','.bmp','.tif','.tiff','.heic','.avif')) for name in files))

def exclusions(cases):
    return [{'case_id':c.get('id',c.get('case_id')), 'reason':'Image inference has been removed'} for c in cases if removed_image_case(c)]

def display_state(state):
    # Read-time projection only: retain every historical row and original stored payload.
    return {**state, 'summary':compare(state.get('rows', []))}


def datasets():
    out = []
    for p in sorted(DATASETS.glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except ValueError:
            continue
        if isinstance(d, dict) and "cases" in d:
            active = select(d["cases"])
            cats = sorted({c["category"] for c in active})
            out.append({"id": p.stem, "name": d.get("name", p.stem), "version": d.get("version"), "cases": len(active), "excluded_cases": exclusions(d["cases"]),
                        "categories": cats, "description": d.get("description", "")})
    for d in custom_datasets.list_all():
        out.append({"id":d["id"],"name":d["name"],"version":d["version"],"cases":len(select(d["cases"])),"excluded_cases":exclusions(d["cases"]),"categories":sorted({c["category"] for c in select(d["cases"])}),"custom":True,"runnable":d["validation"]["runnable"]})
    return out


def load(dataset_id):
    if dataset_id.startswith("custom-"):
        return custom_datasets.read(dataset_id)
    p = DATASETS / f"{dataset_id}.json"
    if not p.exists() or not re.fullmatch(r"[\w\-]+", dataset_id):
        raise ValueError("Unknown dataset")
    return json.loads(p.read_text())


# ------------------------------------------------------------------ correctness
ABSENT_RE = re.compile(r"(do(?:es)? not (?:contain|provide|mention|specify|include|state)|not (?:mentioned|provided|specified|stated|found)|no information|insufficient (?:document )?evidence)", re.I)


def _numbers(text):
    s = normalise(re.sub(r"(?<!\\)\[[^\]]*\]", " ", text))
    s = re.sub(r"[₹$€£]", " ", s)
    return [float(x) for x in re.findall(rf"(?<![\w.]){NUM}", s)]


def numeric_response_text(answer,question=""):
    """Prefer explicit final claims over incidental operands, rates and input lists."""
    plain=normalise_digits(answer.replace("**", ""))
    final=re.search(r"(?:^|\n)(?:[-*+]\s+)?(?:#{1,6}\s*)?final answer\s*(?::\s*|\n+)([\s\S]+?)(?=\n#{1,6}\s|\Z)",plain,re.I)
    if final:return final.group(1)
    result_claim=re.search(r'(?:^|\n)\s*(?:[-*+]\s+)?(?:result|answer)\s*[:=]\s*(.+)',plain,re.I)
    if result_claim:return result_claim.group(1)
    # Read a final displayed equation result, including LaTeX unit annotations.
    displayed=re.findall(r"=\s*("+NUM+r")\s*(?:\\(?:text|mathrm)\{[^{}]*\}\s*)?(?:\\\)|\\\]|\$\$)",plain,re.M)
    if displayed:return displayed[-1]
    requested_stat=re.search(r'\b(population|sample)\s+(variance|standard deviation)\b',question,re.I)
    if requested_stat:
        population=requested_stat[1].lower();stat=requested_stat[2].lower()
        match=re.search(r'(?:'+re.escape(stat)+r'\s+'+population+'|'+population+r'\s+'+re.escape(stat)+r')\s*(?:=|:|is)\s*('+NUM+r')',plain,re.I)
        if match:return match.group(1)
    interest=re.search(r"(?:simple interest|compound interest|interest earned|interest amount|\bCI\b)\s*(?:=|:|is)\s*[₹$]?\s*("+NUM+r")",plain,re.I)
    if interest and "interest" in question.lower() and not re.search(r"final amount|maturity|balance|future value",question,re.I):return interest.group(1)
    if final:return final.group(1)
    if interest:return interest.group(1)
    conclusions=[line for line in plain.splitlines() if re.search(r"\b(in conclusion|in summary|therefore|thus|answer is|result is)\b",line,re.I) and _numbers(line)]
    if conclusions:return conclusions[-1]
    equation_results=re.findall(r"=\s*("+NUM+r")\s*(?:\\\]|\$\$)",answer,re.M)
    if equation_results:return equation_results[-1]
    standalone=re.findall(r'(?:^|\n)\s*('+NUM+r')\s*(?:[a-zA-Z°%][a-zA-Z°/ %]*)?\s*(?=\n|$)',plain)
    if standalone:return standalone[-1]
    first=plain.strip().split("\n")[0]
    if '=' in first:return first.rsplit('=',1)[-1]
    return first


def grade(case, trace):
    exp = case["expected"]
    ans = trace.get("answer") or ""
    if exp.get("type") in ("clarification","disclosure"):
        allowed=("completed","uncertain","needs_clarification","unsupported")
        return {"correct":trace.get("status") in allowed and any(word.casefold() in ans.casefold() for word in exp["accept"]),"method":"explicit clarification/disclosure rubric"}
    if trace.get("status") not in ("completed", "uncertain"):
        return {"correct": False, "method": "not completed", "detail": trace.get("status")}
    t = exp["type"]
    if t == "exact":
        return {"correct": " ".join(ans.casefold().split()) == " ".join(str(exp["value"]).casefold().split()), "method": "normalized exact match"}
    if t == "numeric":
        target, tol = float(exp["value"]), exp.get("tolerance", 0.01)
        rel = exp.get("rel_tolerance", 1e-4)
        ok = lambda v: abs(v - target) <= max(tol, abs(target) * rel)
        first=numeric_response_text(ans,case.get("prompt",trace.get("prompt","")))
        def normalized_numbers(text):
            if exp.get("unit") in ("%","percent","percentage"):return _numbers(text)
            # Percentage notation is a fraction, not the same bare number.
            text=re.sub(r"("+NUM+r")\s*(?:%|\bpercent\b)",lambda m:str(float(m.group(1).replace(',',''))/100),text,flags=re.I)
            return _numbers(text)
        first_nums, all_nums = normalized_numbers(first), normalized_numbers(ans)
        hit_first = any(ok(v) for v in first_nums)
        hit_any = any(ok(v) for v in all_nums)
        correct = hit_first or (hit_any and not first_nums)
        method = "numeric (first line)" if hit_first else "numeric (body, first line has no numbers)" if correct else "numeric mismatch"
        if correct and exp.get("unit"):
            units_ok = any(re.search(r"(?<![a-z])" + re.escape(u.lower()) + r"(?![a-z])", ans.lower()) for u in [exp["unit"]] + exp.get("unit_aliases", []))
            correct = units_ok
            method += "; unit " + ("present" if units_ok else "missing")
        return {"correct": correct, "method": method, "found": first_nums[:5] or all_nums[:5]}
    if t == "text":
        acc = any(re.search(r"(?<!\w)" + re.escape(a.lower()) + r"(?!\w)", ans.lower()) for a in exp["accept"])
        rej = [r for r in exp.get("reject", []) if re.search(r"(?<!\w)" + re.escape(r.lower()) + r"(?!\w)", ans.lower())]
        return {"correct": acc and not rej, "method": "accepted-form match" + (f"; contradiction {rej}" if rej else "")}
    if t == "absent":
        ok = bool(ABSENT_RE.search(ans))
        bad = [r for r in exp.get("reject", []) if r.lower() in ans.lower()]
        return {"correct": ok and not bad, "method": "absence statement required"}
    if t == "rubric":
        groups = exp["groups"]
        hits = sum(any(k.lower() in ans.lower() for k in g) for g in groups)
        need = exp.get("min_groups", len(groups))
        return {"correct": hits >= need, "method": f"rubric keyword proxy {hits}/{len(groups)} concept groups (need {need}); not a human judgment"}
    return {"correct": False, "method": "unknown expectation type"}


# ------------------------------------------------------------------ metrics
def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(rows):
    rows = [r for r in rows if not removed_image_case(r)]
    n = len(rows)
    if not n:
        return {"attempted": 0}
    completed = [r for r in rows if r["status"] in ("completed", "uncertain")]
    correct = [r for r in rows if r["correct"]]
    failed = [r for r in rows if r["status"] in ("failed", "error", "no_feasible_route", "stopped", "cancelled")]
    unsupported = [r for r in rows if r["status"] in ("unsupported", "needs_clarification")]
    lat = [r["duration_ms"] for r in rows]
    ok_lat = [r["duration_ms"] for r in correct]
    costs = [r["cost"] for r in rows]
    cost = sum(c for c in costs if c is not None) if all(c is not None for c in costs) else None
    timeouts=[r for r in rows if r.get("failure_category") in ("provider_timeout","timeout","verification_timeout") or re.search(r"timed out|deadline reached|inference timeout",str(r.get("error") or '')+' '+str(r.get("termination") or ''),re.I)]
    routed=[r for r in rows if r.get("routing_correct") is not None]
    telemetry=[r for r in rows if "local_execution" in r]
    recovered=[r for r in telemetry if r.get("availability_failovers",0)]
    return {
        "local_execution_percentage":round(100*sum(r['local_execution'] for r in telemetry)/len(telemetry),2) if telemetry else None,
        "cloud_calls_avoided_lower_bound":sum(r['local_execution'] and r['correct'] for r in telemetry) if telemetry else None,
        "cloud_calls_avoided_basis":"one cloud call per successful fully local request; conservative fixed-LLM counterfactual, not observed provider billing",
        "failover_recovery_rate":sum(r['status'] in ('completed','uncertain') for r in recovered)/len(recovered) if recovered else None,
        "failover_requests":len(recovered),
        "quota_failures":sum(r.get('quota_failures',0) for r in telemetry) if telemetry else None,
        "timeouts":len(timeouts),"timeout_rate":round(len(timeouts)/n,4),
        "routing_evaluated":len(routed),"routing_correctness":round(sum(r['routing_correct'] for r in routed)/len(routed),4) if routed else None,
        "attempted": n, "completed": len(completed), "correct": len(correct), "incorrect": len(completed) - len([r for r in completed if r["correct"]]),
        "failed": len(failed), "unsupported_or_clarification": len(unsupported),
        "task_success_rate": round(len(correct) / n, 4), "accuracy_among_completed": round(len([r for r in completed if r["correct"]]) / len(completed), 4) if completed else None,
        "failure_rate": round(len(failed) / n, 4),
        "mean_latency_ms": round(statistics.fmean(lat), 2), "median_latency_ms": round(statistics.median(lat), 2), "p95_latency_ms": round(percentile(lat, 0.95), 2),
        "successful_mean_latency_ms": round(statistics.fmean(ok_lat), 2) if ok_lat else None,
        "successful_median_latency_ms": round(statistics.median(ok_lat), 2) if ok_lat else None,
        "tokens": sum(r["tokens"] for r in rows), "estimated_cost_usd": cost if cost is not None else None,
        "cost_status": "estimated list price" if cost is not None else "unavailable or partial (unpriced model or sandbox)",
        "model_calls": sum(r["model_calls"] for r in rows), "tool_calls": sum(r["tool_calls"] for r in rows),
        "escalations": sum(r["escalations"] for r in rows),
        "verified": sum(1 for r in rows if r.get("verification") in ("deterministically_verified", "evidence_supported", "model_verified")),
    }


def pct_improvement(base, new):
    if base is None or new is None or base == 0:
        return None
    return round((base - new) / base * 100, 2)


def compare(rows):
    excluded = [r for r in rows if removed_image_case(r)]
    rows = [r for r in rows if not removed_image_case(r)]
    a = summarize([r for r in rows if r["arm"] == "adaptive"])
    f = summarize([r for r in rows if r["arm"] == "fixed"])
    by_case = {}
    for r in rows:
        by_case.setdefault(r["case_id"], {})[r["arm"]] = r
    matched = [v for v in by_case.values() if "adaptive" in v and "fixed" in v and v["adaptive"]["correct"] and v["fixed"]["correct"]]
    out = {"adaptive": a, "fixed": f, "matched_successful_cases": len(matched), "cases": len(by_case), "excluded_image_executions":len(excluded), "excluded_image_cases":len({r["case_id"] for r in excluded}), "exclusion_note":"Removed image inference excluded from current metrics; historical rows retained. Audio remains supported."}
    if matched:
        la = statistics.fmean(m["adaptive"]["duration_ms"] for m in matched)
        lf = statistics.fmean(m["fixed"]["duration_ms"] for m in matched)
        out["matched_latency_ms"] = {"adaptive": round(la, 2), "fixed": round(lf, 2)}
        out["latency_improvement_pct_matched"] = pct_improvement(lf, la)
        out["model_calls_matched"] = {"adaptive": sum(m["adaptive"]["model_calls"] for m in matched), "fixed": sum(m["fixed"]["model_calls"] for m in matched)}
        out["tokens_matched"] = {"adaptive": sum(m["adaptive"]["tokens"] for m in matched), "fixed": sum(m["fixed"]["tokens"] for m in matched)}
    else:
        out["latency_improvement_pct_matched"] = None
        out["latency_note"] = "not comparable: no case was answered correctly by both pipelines"
    if a.get("attempted") and f.get("attempted"):
        out["accuracy_difference"] = round(a["task_success_rate"] - f["task_success_rate"], 4)
        out["cost_improvement_pct"] = pct_improvement(f.get("estimated_cost_usd"), a.get("estimated_cost_usd"))
        out["token_reduction_pct"] = pct_improvement(f["tokens"] or None, a["tokens"])
        out["model_call_reduction_pct"] = pct_improvement(f["model_calls"] or None, a["model_calls"])
    if len(by_case) < 30:
        out["sample_size_warning"] = f"Only {len(by_case)} cases: differences are not statistically reliable."
    return out


# ------------------------------------------------------------------ fixtures
def ensure_samples(case, created):
    docs, atts = list(dict.fromkeys(case.get("document_ids", []))), []
    for name in case.get("documents", []):
        p = SAMPLES / name
        text = p.read_text() if p.suffix == ".txt" else None
        if p.suffix == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(p))
            pages = [(i + 1, pg.extract_text() or "") for i, pg in enumerate(reader.pages)]
        else:
            pages = [(1, text)]
        docs.append(storage.ingest(name, pages))
    for name in case.get("attachments", []):
        p = SAMPLES / name
        raw = p.read_bytes()
        aid = uuid.uuid4().hex
        with storage.db() as c:
            c.execute("INSERT INTO attachments(id,name,mime,payload,created,owner_id) VALUES(?,?,?,?,datetime('now'),?)", (aid, name, MIME[p.suffix], raw,storage._owner_id()))
        atts.append(aid)
        created.append(aid)
    return docs, atts


def estimate(dataset_id, count=None, categories=None, baseline="fixed_medium", mode="live", profile="auto", provider_mode="HYBRID_FREE"):
    from . import providers, intent
    d=load(dataset_id)
    cases=select(d["cases"],count,categories)
    if not cases:raise ValueError("No test cases match the selected categories")
    tier,verify=routing.BASELINES.get(baseline,("medium",False))
    predicted_calls=0;local=0;latency=0;costs=[]
    input_tokens=sum(max(1,len(c["prompt"])//4)+1024 for c in cases)
    for case in cases:
        analysis=intent.classify(case["prompt"],has_documents=bool(d.get("reference_ids") or case.get("documents") or case.get("document_ids")))
        try:
            plan,_=routing.plan(Request(prompt=case["prompt"],mode=mode,profile=profile,provider_mode=provider_mode),analysis)
            predicted_calls+=plan.model_calls
            local+=plan.model_calls==0
            latency+=plan.predicted_latency_ms
            costs.append(plan.expected_cost if mode=="live" else None)
        except routing.NoFeasibleRoute:
            predicted_calls+=3;costs.append(None)
    fixed_calls=len(cases)*(1+verify)
    token=providers.PROVIDER_MODE.set(provider_mode)
    try:model,_=routing.baseline_model(baseline,mode)
    finally:providers.PROVIDER_MODE.reset(token)
    fixed_cost=providers.estimate_cost(model,input_tokens,1536*len(cases)) if mode=="live" else None
    verifier_cost=providers.estimate_cost(providers.model_id("verifier"),input_tokens,400*len(cases)) if verify and mode=="live" else 0
    total_cost=(sum(costs)+fixed_cost+verifier_cost) if all(c is not None for c in costs) and fixed_cost is not None and verifier_cost is not None else None
    return {"excluded_cases":exclusions(d["cases"]), "cases":len(cases),"likely_local_only_cases":local,"adaptive_model_calls_estimate":predicted_calls,
            "adaptive_model_calls_upper_estimate":len(cases)*Budget().model_calls,"fixed_model_calls":fixed_calls,
            "estimated_tokens":(input_tokens*2)+(predicted_calls+fixed_calls)*1536,
            "estimated_cost_usd":total_cost,"estimated_duration_ms":latency+len(cases)*routing.PRIOR_LATENCY[tier],
            "fixed_tier":tier,"fixed_model":model if mode=="live" else "sandbox",
            "quota_requirements":[{"model":m,"configured_limits":providers.rate_limits(m),"requests_today_observed":providers.model_health(m)["requests_today"]} for m in providers.all_models()],
            "exchange_rate":currency.snapshot(),
            "warning":"Estimates include a 1024-token context assumption per case. Retries, evidence size and provider thinking can increase usage. Quotas are configured/observed locally, not remaining provider balances." if mode=="live" else "Sandbox fixtures: no live API calls or real model-performance claims."}


def select(cases, count=None, categories=None):
    cases = [c for c in cases if not removed_image_case(c)]
    if categories:
        cases = [c for c in cases if c["category"] in categories]
    return cases[:count] if count else cases


async def pace(model, deadline, cancelled=lambda:False):
    """Local counter/cooldown admission only; no quota-probing API request."""
    from . import providers
    if not model or model.startswith('ollama:'):return 0.0
    now=time.time();st=providers.state(model);wait=0.0
    if st.get('last_error_category') in ('rate_limit_minute','rate_limit_tokens'):
        wait=max(0,st.get('cooldown_until',0)-now)
    limit=providers.rate_limits(model).get('rpm');recent=sorted(t for t in st.get('minute',[]) if now-t<60)
    if limit and len(recent)>=limit:wait=max(wait,recent[-int(limit)]+60-now+.1)
    if wait>65 or time.monotonic()+wait>=deadline:return 0.0
    started=time.monotonic()
    while wait>0 and not cancelled():
        step=min(1,wait);await asyncio.sleep(step);wait-=step
    return (time.monotonic()-started)*1000


async def run(id, mode, profile, dataset_id="smoke_v3", count=None, categories=None, baseline="fixed_medium", record=False, threshold=.85, max_total_cost_usd=None, max_seconds=300, fx=None, provider_mode="HYBRID_FREE"):
    state = RUNS[id]
    rows, created = list(state.get("rows",[])), []
    token = storage.RECORD_OBSERVATIONS.set(False if dataset_id.startswith("custom-") else record)
    try:
        d = state.pop("dataset_snapshot",None) or load(dataset_id)
        cases = select(d["cases"], count, categories)
        state["excluded_cases"] = exclusions(d["cases"])
        if not cases: raise ValueError("No cases match the selected categories")
        if d.get("custom"):
            validation = custom_datasets.validate(cases, d.get("reference_ids", []))
            if not validation["runnable"]: raise ValueError("Fix dataset validation errors before execution")
        signature=hashlib.sha256(json.dumps({"cases":cases,"mode":mode,"provider_mode":provider_mode,"profile":profile,"baseline":baseline,"threshold":threshold,"max_seconds":max_seconds,"max_cost":max_total_cost_usd},sort_keys=True).encode()).hexdigest()
        if rows and state.get("run_signature")!=signature:raise ValueError("Resume configuration or dataset changed; start a new benchmark")
        state['run_signature']=signature
        completed_pairs={(r['case_id'],r['arm']) for r in rows}
        state.pop('cancelled',None)
        per_execution_seconds = min(300, max_seconds / (2 * len(cases)))
        if per_execution_seconds < 1: raise ValueError("Allow at least one second per pipeline execution")
        per_execution_cost = min(100, max_total_cost_usd/(2*len(cases))) if max_total_cost_usd is not None else None
        shared_budget = Budget(seconds=per_execution_seconds, max_cost=per_execution_cost)
        deadline = time.monotonic() + max_seconds
        state.update(provider_mode=provider_mode, exchange_rate=fx or currency.snapshot(), max_total_cost_usd=max_total_cost_usd, max_seconds=max_seconds)
        state.update(total=len(cases) * 2, dataset=dataset_id, dataset_version=d.get("version"), baseline=baseline, profile=profile,
                     config={"order": "alternating arm order per case", "cache": "none", "concurrency": 1, "retries": "provider default (≤2 per attempt)",
                             "budget": shared_budget.model_dump(), "threshold": threshold, "baseline": baseline, "adaptive_profile": profile,
                             "fixed_tier_model": routing.providers.model_id(routing.BASELINES.get(baseline, ("medium",))[0]) if mode == "live" else "sandbox"})
        for i, case in enumerate(cases):
            if state.get("cancelled"):
                break
            missing = [n for n in case.get("documents", []) + case.get("attachments", []) if not (SAMPLES / n).exists()]
            if missing:
                state.setdefault("skipped_cases", []).append({"case_id": case["id"], "reason": "sample file missing: " + ", ".join(missing)})
                continue
            docs, atts = ensure_samples(case, created)
            docs = list(dict.fromkeys(d.get("reference_ids", []) + docs))
            for arm in (["adaptive", "fixed"] if i % 2 == 0 else ["fixed", "adaptive"]):
                if (case["id"],arm) in completed_pairs:continue
                if state.get("cancelled"):
                    break
                if deadline-time.monotonic() < 1:
                    state["cancelled"] = True
                    state["termination"] = "Benchmark time budget reached; completed results preserved"
                    break
                tier=routing.BASELINES.get(baseline,("medium",False))[0] if arm=='fixed' else ('light' if case['category'] in ('factual','coding') else 'medium')
                wait_ms=await pace(routing.providers.model_id(tier),deadline,lambda:state.get('cancelled',False)) if mode=='live' and provider_mode!='LOCAL_ONLY' else 0
                state['quota_wait_ms']=state.get('quota_wait_ms',0)+wait_ms
                req = Request(prompt=case["prompt"], mode=mode, profile=profile, provider_mode=provider_mode, baseline=baseline if arm == "fixed" else False,
                              document_ids=docs, attachment_ids=atts, threshold=threshold, budget=shared_budget.model_copy(update={"seconds":min(per_execution_seconds,max(1,deadline-time.monotonic()))}))
                e = Execution(req)
                state["execution"] = e
                state["current"] = f"{case['id']} ({arm})"
                await e.run()
                t = e.trace
                g = grade(case, t)
                reference=case.get('reference_routing') if arm=='adaptive' else None
                routing_correct=None
                if reference:
                    operations={n['operation'] for plan in t['plans'] for n in plan['nodes'] if n['status']=='completed'}
                    routing_correct=(all(tool in t['tools_used'] for tool in reference.get('tools_all',[])) and
                        t['model_calls']>=reference.get('min_model_calls',0) and t['model_calls']<=reference.get('max_model_calls',100) and
                        (not reference.get('operations_any') or bool(operations & set(reference['operations_any']))) and
                        (not reference.get('statuses') or t['status'] in reference['statuses']))
                availability_events=[e for e in t.get('escalation_log',[]) if e.get('failure_category','').removeprefix('provider_') in ('rate_limit_minute','rate_limit_tokens','quota_daily','quota_project','timeout','provider_timeout','server_temporary','network','unavailable','model_not_found','cooldown')]
                rows.append({"local_execution":all(m.startswith('ollama:') for m in t.get('models_used',[])) and not t.get('simulated'),
                             "availability_failovers":len(availability_events),"quota_failures":sum(e.get('failure_category','').removeprefix('provider_') in ('rate_limit_minute','rate_limit_tokens','quota_daily','quota_project') for e in availability_events),
                             "simulated":bool(t.get('simulated')),"provider_executions":t.get('provider_executions',[]),"quota_wait_ms":wait_ms,"models_used":t.get('models_used',[]),"tools_used":t.get('tools_used',[]),"failure_category":(t.get('error') or {}).get('category'),"routing_correct":routing_correct,
                             "case_id": case["id"], "category": case["category"], "arm": arm, "prompt": case["prompt"], "trace_id": t["id"],
                             "status": t["status"], "answer": t["answer"], "expected_answer":case["expected"], "route": t["plans"][-1]["id"] if t["plans"] else None,
                             "duration_ms": t["duration_ms"], "tokens": t["tokens"], "cost": t["cost"], "model_calls": t["provider_attempts"],
                             "tool_calls": t["tool_calls"], "escalations": t["escalations"],
                             "verification": (t.get("verification") or {}).get("status"), "confidence": (t.get("confidence") or {}).get("score"),
                             "correct": g["correct"], "grading": g["method"], "error": (t.get("error") or {}).get("message") if t.get("error") else None,
                             "termination": t.get("termination")})
                if t["status"]=="cancelled":
                    state["cancelled"]=True;state["termination"]="Benchmark stopped after the current execution was cancelled; recorded progress preserved"
                state["completed"] = len(rows)
                state["rows"] = rows
                state["summary"] = compare(rows)
                with storage.db() as con:
                    con.execute("INSERT OR REPLACE INTO benchmarks VALUES(?,?,?)", (id,mode,json.dumps({k:v for k,v in state.items() if k!="execution"},default=str)))
        state["summary"] = compare(rows)
        state["status"] = "cancelled" if state.get("cancelled") else "completed"
        state["note"] = "Completed means execution ended, not that cases passed." + (" SANDBOX FIXTURES: not evidence of real model efficiency." if mode == "sandbox" else "")
    except Exception as e:
        state["status"] = "error"
        state["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        storage.RECORD_OBSERVATIONS.reset(token)
        state.pop("execution", None)
        state["summary"] = compare(rows)
        state["finished"] = time.time()
        with storage.db() as c:
            for aid in created:
                c.execute("DELETE FROM attachments WHERE id=?", (aid,))
            c.execute("INSERT OR REPLACE INTO benchmarks VALUES(?,?,?)", (id, mode, json.dumps(state, default=str)))


def to_csv(state):
    import csv
    import io
    buf = io.StringIO()
    cols = ["case_id", "category", "arm", "status", "correct", "grading", "route", "duration_ms", "tokens", "cost", "model_calls", "tool_calls",
            "escalations", "verification", "confidence", "prompt", "expected_answer", "answer", "error", "display_cost", "display_currency", "usd_inr_rate", "rate_date"]
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in state.get("rows", []):
        w.writerow({**r,"display_currency":state.get("display_currency","USD"),"usd_inr_rate":(state.get("exchange_rate") or {}).get("rate"),"rate_date":(state.get("exchange_rate") or {}).get("date")})
    return buf.getvalue()
