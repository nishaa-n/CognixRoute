"""Routing-policy learning from genuine, labelled execution observations.

collect   execute every feasible route family for each TRAIN/VALIDATION routing case and grade it
          (counterfactual collection: all alternatives are actually executed, never simulated in live mode)
fit       smoothed per-(intent group, route family) success/reliability table + a small logistic
          route-success predictor (pure Python) when enough labelled data exists
evaluate  offline counterfactual evaluation on held-out TEST cases: does the policy pick a route that
          was actually correct, at what latency/calls, versus the heuristic prior and a fixed baseline
activate  only if validation shows it is not worse than the heuristic policy

Failed executions inform reliability only; their latency is never used as success latency.
Mode (live/sandbox) is part of every key: sandbox data can never train or activate a live policy.
"""

import json
import hashlib
import math
import random
import statistics
import time
from pathlib import Path

from . import benchmarks, routing, storage, intent
from .execution import Execution
from .schemas import Budget, Request

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "datasets" / "routing" / "routing_cases_v3.json"
MIN_SAMPLES = 5


def load_cases():
    d = json.loads(CASES.read_text())
    return d["cases"], d.get("version")


async def collect(mode, splits=("train", "validation", "test"), limit=None, on_progress=None, cancel=lambda: False, provider_mode="HYBRID_FREE"):
    cases, version = load_cases()
    cases = [c for c in cases if c["split"] in splits][: limit or None]
    checkpoint=storage.workspace_data()/"router-training"/mode/"collection_v3.json"
    signature=hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest()
    previous=json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    rows=previous.get("rows",[]) if previous.get("case_signature")==signature and previous.get("provider_mode")==provider_mode else []
    if rows and previous.get('mode')==mode and previous.get('partial') is False:
        validate_collection(previous,mode,provider_mode)
        if on_progress:on_progress(len(cases),len(cases))
        return {**previous,'reused_checkpoint':True}
    completed={(row["case_id"],row["route_family"]) for row in rows}
    created=[]
    for ci, case in enumerate(cases):
        if cancel():
            break
        docs, atts = benchmarks.ensure_samples(case, created)
        base = Request(prompt=case["prompt"], mode=mode, provider_mode=provider_mode, document_ids=docs, attachment_ids=atts)
        a = intent.classify(case["prompt"], [{"mime": benchmarks.MIME[Path(n).suffix], "name": n} for n in case.get("attachments", [])], bool(docs), len(storage.document_ids()))
        try:
            chosen, alts = routing.plan(base, a, ctx={"use_policy": False})
        except routing.NoFeasibleRoute:
            continue
        families = [chosen] + [p for p in alts if not p.rejections]
        seen = set()
        for p in families:
            if p.family in seen:
                continue
            seen.add(p.family)
            if cancel():break
            if (case["id"],p.family) in completed:continue
            req = Request(prompt=case["prompt"], mode=mode, provider_mode=provider_mode, document_ids=docs, attachment_ids=atts, candidate=p.id,
                          budget=Budget(escalations=0))
            e = Execution(req)
            token = storage.RECORD_OBSERVATIONS.set(False)
            try:
                await e.run()
            finally:
                storage.RECORD_OBSERVATIONS.reset(token)
            t = e.trace
            g = benchmarks.grade(case, t)
            status = t["status"]
            outcome = ("correct" if g["correct"] else "incorrect") if status in ("completed", "uncertain") else \
                      ("provider_failure" if (t.get("error") or {}).get("category", "").startswith("provider_") else status)
            from . import answer_calibration
            conf = t.get("confidence") or {}
            vstatus = conf.get("status") or (t.get("verification") or {}).get("status") or "unverified"
            cfeats = conf.get("features") or answer_calibration.features(a, vstatus, False, bool(t.get("error")), p.expected_quality)
            row = {"case_id": case["id"], "split": case["split"], "intent_group": a["group"], "intent": a["intent"], "complexity": a["score"],
                   "route": p.id, "route_family": p.family, "outcome": outcome, "correct": int(bool(g["correct"])),
                   "latency_ms": t["duration_ms"], "model_calls": t["provider_attempts"], "tokens": t["tokens"], "cost": t["cost"],
                   "confidence": conf.get("score"), "confidence_features": cfeats, "verification_status": vstatus,
                   "trace_id": t["id"],"provider_mode":provider_mode,
                   "models":t.get("models_used",[]),"providers":sorted({item["provider"] for item in t.get("provider_executions",[])}),
                   "provider_executions":t.get("provider_executions",[]),"token_breakdown":t.get("token_breakdown"),"termination":t.get("termination"),"escalations":t.get("escalations",0)}
            rows.append(row)
            completed.add((case["id"],p.family))
            checkpoint.parent.mkdir(parents=True,exist_ok=True)
            interim={"purpose":"route_collection","mode":mode,"provider_mode":provider_mode,"case_signature":signature,"dataset_version":version,"rows":rows,"partial":True}
            temporary=checkpoint.with_suffix('.tmp');temporary.write_text(json.dumps(interim,indent=2));temporary.replace(checkpoint)
            storage.observe(mode=mode, trace_id=t["id"], intent=a["intent"], intent_group=a["group"], complexity=a["score"], category=a["category"],
                            route=p.id, route_family=p.family, tier=p.family.split(":")[1].split("+")[0] if ":" in p.family else None, model=";".join(t.get("models_used",[])) or None,
                            profile="collection", outcome="success" if g["correct"] else ("provider_failure" if outcome == "provider_failure" else "incorrect" if status in ("completed", "uncertain") else status),
                            verified=int((t.get("confidence") or {}).get("verified", False)), correct=int(bool(g["correct"])),
                            latency_ms=t["duration_ms"], model_calls=t["provider_attempts"], tool_calls=t["tool_calls"], tokens=t["tokens"],
                            cost=t["cost"], failure_category=(t.get("error") or {}).get("category"), source="collection",
                            confidence_features=cfeats, verification_status=vstatus)
        if on_progress:
            on_progress(ci + 1, len(cases))
    with storage.db() as c:
        for aid in created:
            c.execute("DELETE FROM attachments WHERE id=? AND owner_id=?", (aid,storage._owner_id()))
    result = {"purpose": "route_collection", "mode": mode, "provider_mode":provider_mode,"case_signature":signature,"partial":bool(cancel()),"dataset_version": version, "rows": rows, "created": time.time(),
              "note": "SANDBOX fixtures: pipeline validation only" if mode == "sandbox" else "live executions"}
    storage.set_config(f"collection:{mode}", {"rows": len(rows), "created": result["created"], "dataset_version": version})
    out = storage.workspace_data() / "router-training" / mode
    out.mkdir(parents=True, exist_ok=True)
    (out / "collection_v3.json").write_text(json.dumps(result, indent=2))
    return result


def _table(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["intent_group"], r["route_family"]), []).append(r)
    table = []
    for (g, fam), items in sorted(groups.items()):
        succ = sum(r["correct"] for r in items)
        prov = sum(r["outcome"] == "provider_failure" for r in items)
        ok_lat = [r["latency_ms"] for r in items if r["correct"]]
        table.append({"intent_group": g, "route_family": fam, "samples": len(items), "successes": succ,
                      "smoothed_success": round((succ + 2) / (len(items) + 3), 4), "reliability": round(1 - (prov + 0.5) / (len(items) + 1), 4),
                      "success_latency_ms": round(statistics.median(ok_lat), 1) if ok_lat else None,
                      "mean_model_calls": round(statistics.fmean(r["model_calls"] for r in items), 3),
                      "mean_cost_usd":statistics.fmean(r['cost'] for r in items) if all(r.get('cost') is not None for r in items) else None,
                      "observed_models":sorted({model for r in items for model in r.get('models',[])})})
    return table


def _features(r, vocab):
    x = [1.0, float(r["complexity"] or 0)]
    for key in vocab:
        x.append(1.0 if key in (r["intent_group"], r["route_family"], r["route_family"].split("+")[0]) else 0.0)
    return x


def _logistic(rows, vocab, epochs=400, lr=0.3, l2=0.01):
    w = [0.0] * (2 + len(vocab))
    data = [(_features(r, vocab), r["correct"]) for r in rows]
    for _ in range(epochs):
        grad = [0.0] * len(w)
        for x, y in data:
            p = 1 / (1 + math.exp(-sum(a * b for a, b in zip(w, x))))
            for i, xi in enumerate(x):
                grad[i] += (p - y) * xi
        w = [wi - lr * (gi / len(data) + l2 * wi) for wi, gi in zip(w, grad)]
    return w


def _predict(w, r, vocab):
    return 1 / (1 + math.exp(-sum(a * b for a, b in zip(w, _features(r, vocab)))))


def _brier(preds):
    return round(statistics.fmean((p - y) ** 2 for p, y in preds), 4) if preds else None


def validate_collection(col,mode,provider_mode=None):
    if col.get('mode')!=mode or provider_mode and col.get('provider_mode','HYBRID_FREE')!=provider_mode:
        raise ValueError('Collection mode/provider mismatch')
    identities={}
    for row in col.get('rows',[]):
        if mode=='live' and ('sandbox' in row.get('providers',[]) or 'sandbox-fixture' in row.get('models',[])):
            raise ValueError('Sandbox observations cannot train or evaluate a Live policy')
        for identity in (row.get('case_id'),' '.join(row.get('prompt','').casefold().split())):
            if identity:identities.setdefault(identity,set()).add(row.get('split'))
    if any(len(splits)>1 for splits in identities.values()):raise ValueError('Case or request overlap across independent partitions')


def fit(mode, provider_mode=None):
    path = storage.workspace_data() / "router-training" / mode / "collection_v3.json"
    if not path.exists():
        raise ValueError("Collect observations first")
    col = json.loads(path.read_text())
    validate_collection(col,mode,provider_mode)
    if provider_mode and col.get("provider_mode","HYBRID_FREE") != provider_mode:
        raise ValueError("Collection provider profile mismatch; collect for the selected provider first")
    if col["mode"] != mode:
        raise ValueError("Collection mode mismatch")
    train = [r for r in col["rows"] if r["split"] == "train"]
    val = [r for r in col["rows"] if r["split"] == "validation"]
    partitions={name:{' '.join(r.get('prompt','').casefold().split()) for r in col['rows'] if r['split']==name and r.get('prompt')} for name in ('train','validation','test')}
    if any(partitions[a]&partitions[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):
        raise ValueError('Training/evaluation prompt overlap; collection must be split independently')
    # Add independently validated corrections only to training. Evaluation request
    # texts, including the consumed classifier final set, stay quarantined.
    cases,_=load_cases()
    protected={' '.join(c['prompt'].casefold().split()) for c in cases if c['split']!='train'}
    ds=ROOT/'datasets/intent/intent_dataset_v2.jsonl'
    if ds.exists():protected|={' '.join(r['text'].casefold().split()) for r in map(json.loads,ds.read_text().splitlines()) if r['split']!='train'}
    protected|=partitions['validation']|partitions['test']
    for dataset in (ROOT/'datasets/evaluation').glob('*.json'):
        document=json.loads(dataset.read_text())
        if isinstance(document,dict):protected|={' '.join(c['prompt'].casefold().split()) for c in document.get('cases',[]) if c.get('prompt')}
    seen_feedback=set()
    with storage.db() as con:feedback_rows=[json.loads(r[0]) for r in con.execute('SELECT f.payload FROM feedback f JOIN traces t ON t.id=f.trace_id WHERE t.owner_id=?',(storage._owner_id(),))]
    for f in feedback_rows:
        if not f.get('trusted') or f.get('mode')!=mode or f['trace_id'] in seen_feedback:continue
        t=storage.trace(f['trace_id'])
        if not t or t.get('evaluation_only') or ' '.join(t['prompt'].casefold().split()) in protected:continue
        seen_feedback.add(f['trace_id']);a=t['analysis'];family=(t.get('plans') or [{}])[-1].get('family')
        if not family:continue
        train.append({'case_id':'feedback:'+f['trace_id'],'split':'train','intent_group':a['group'],'complexity':a['score'],'route_family':family,'correct':f['correct'],'outcome':'correct' if f['correct'] else 'incorrect','latency_ms':t['duration_ms'],'model_calls':t['model_calls'],'tokens':t['tokens'],'confidence':t.get('confidence',{}).get('score')})
    if len(train) < 10:
        raise ValueError(f"Insufficient training observations ({len(train)}); need ≥10")
    table = _table(train)
    llm_families = {r["route_family"] for r in train if r["route_family"] != "local"}
    vocab = sorted({r["intent_group"] for r in train} | {r["route_family"] for r in train} | {f.split("+")[0] for f in llm_families})
    supervised = None
    labels = {r["correct"] for r in train}
    if len(train) >= 40 and labels == {0, 1}:
        w = _logistic(train, vocab)
        supervised = {"weights": [round(x, 5) for x in w], "vocab": vocab, "algorithm": "L2 logistic regression (batch GD, 400 epochs, lr 0.3, l2 0.01)"}
    prior = lambda r: routing.QUALITY.get(r["intent_group"], routing.QUALITY["text"]).get("local" if r["route_family"] == "local" else r["route_family"].split(":")[1].split("+")[0] if ":" in r["route_family"] else "medium", 0.6)
    lookup = {(t["intent_group"], t["route_family"]): t for t in table}
    tab_pred = lambda r: lookup.get((r["intent_group"], r["route_family"]), {}).get("smoothed_success", prior(r))
    val_metrics = {"samples": len(val), "brier_prior": _brier([(prior(r), r["correct"]) for r in val]),
                   "brier_table": _brier([(tab_pred(r), r["correct"]) for r in val])}
    if supervised:
        val_metrics["brier_supervised"] = _brier([(_predict(supervised["weights"], r, vocab), r["correct"]) for r in val])
    best = min((k for k in ("brier_table", "brier_supervised") if val_metrics.get(k) is not None), key=lambda k: val_metrics[k], default=None)
    validated = bool(val) and best is not None and val_metrics["brier_prior"] is not None and val_metrics[best] <= val_metrics["brier_prior"]
    policy = {
        "version": 3, "mode": mode, "kind": "smoothed_route_table" + ("+logistic" if supervised and best == "brier_supervised" else ""),
        "dataset_version": col["dataset_version"], "collection_sha256":hashlib.sha256(path.read_bytes()).hexdigest(), "trained": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "training_samples": len(train), "validated_feedback_samples":len(seen_feedback), "validation_samples": len(val), "provider_mode":col.get("provider_mode","HYBRID_FREE"), "min_samples": MIN_SAMPLES, "table": table,
        "supervised": supervised, "validation": val_metrics, "validated": validated,
        "status": "validated" if validated else "not_validated",
        "llm_route_families_observed": sorted(llm_families),
        "limitations": ([] if llm_families else ["No LLM route families observed: the policy can only inform local-tool routes."])
                       + (["SANDBOX fixture data: never usable for live routing."] if mode == "sandbox" else []),
        "feature_schema": ["bias", "complexity"] + vocab,
    }
    storage.set_config(f"router_policy_candidate_v3:{mode}", policy)
    out = storage.workspace_data() / "router-training" / mode
    (out / "policy_v3.json").write_text(json.dumps(policy, indent=2))
    from .activity import log
    log("training","Routing candidate trained",{"mode":mode,"training_samples":len(train),"validation":val_metrics,"validated":validated})
    return policy


def _choose(rows_for_case, scorer):
    return max(rows_for_case, key=scorer)


def evaluate(mode, provider_mode=None):
    """Counterfactual held-out evaluation on TEST cases (all families were executed during collection of test split)."""
    policy = storage.config(f"router_policy_candidate_v3:{mode}") or storage.config(f"router_policy_v3:{mode}")
    if not policy:
        raise ValueError("Fit a policy first")
    if provider_mode and policy.get("provider_mode","HYBRID_FREE") != provider_mode:
        raise ValueError("Policy provider profile mismatch")
    path = storage.workspace_data() / "router-training" / mode / "collection_v3.json"
    col = json.loads(path.read_text())
    validate_collection(col,mode,provider_mode)
    if col.get("mode") != mode or col.get("provider_mode","HYBRID_FREE") != policy.get("provider_mode","HYBRID_FREE"):
        raise ValueError("Evaluation collection mode/provider mismatch")
    if policy.get("collection_sha256") and policy["collection_sha256"]!=hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Collection changed since fitting; do not evaluate a stale candidate")
    test = [r for r in col["rows"] if r["split"] == "test"]
    if not test:
        raise ValueError("No held-out test observations in the collection")
    lookup = {(t["intent_group"], t["route_family"]): t for t in policy["table"]}
    by_case = {}
    for r in test:
        by_case.setdefault(r["case_id"], []).append(r)
    def util(r, use_policy):
        q = routing.QUALITY.get(r["intent_group"], routing.QUALITY["text"]).get("local" if r["route_family"] == "local" else (r["route_family"].split(":")[1].split("+")[0] if ":" in r["route_family"] else "medium"), 0.6)
        t = lookup.get((r["intent_group"], r["route_family"])) if use_policy else None
        if t and t["samples"] >= policy["min_samples"]:
            q = 0.5 * q + 0.5 * t["smoothed_success"]
        lat = (t or {}).get("success_latency_ms") or (1500 if r["route_family"] != "local" else 4)
        return 0.55 * q - 0.15 * (r["model_calls"] / 3) - 0.15 * math.log1p(lat / 1000) / math.log1p(60)
    res = {}
    for name, use in (("policy", True), ("heuristic", False)):
        picks = [_choose(rs, lambda r: util(r, use)) for rs in by_case.values()]
        res[name] = {"routing_accuracy": round(statistics.fmean(p["correct"] for p in picks), 4),
                     "mean_model_calls": round(statistics.fmean(p["model_calls"] for p in picks), 3),
                     "mean_latency_ms": round(statistics.fmean(p["latency_ms"] for p in picks), 1)}
    oracle = round(statistics.fmean(max(r["correct"] for r in rs) for rs in by_case.values()), 4)
    report = {"purpose": "held_out_counterfactual_route_evaluation", "mode": mode, "cases": len(by_case), "results": res, "oracle_accuracy": oracle,
              "policy_not_worse": res["policy"]["routing_accuracy"] >= res["heuristic"]["routing_accuracy"],
              "limitations": "Small dataset; one execution per route; expected-answer grading proxy." + (" SANDBOX fixtures." if mode == "sandbox" else "")}
    policy["heldout"] = report
    storage.set_config(f"router_policy_candidate_v3:{mode}", policy)
    (storage.workspace_data() / "router-training" / mode / "evaluation_v3.json").write_text(json.dumps(report, indent=2))
    return report


def activate(mode, force=False, provider_mode=None):
    p = storage.config(f"router_policy_candidate_v3:{mode}")
    if not p:
        raise ValueError("No fitted candidate policy")
    if provider_mode and p.get("provider_mode","HYBRID_FREE") != provider_mode:
        raise ValueError("Policy provider profile mismatch")
    if force:
        raise ValueError("Deployment validation cannot be bypassed")
    if p["mode"] != mode:
        raise ValueError("Policy mode mismatch")
    if not p.get("validated") and not force:
        raise ValueError("Policy did not pass validation (Brier score not better than heuristic prior); it will not replace the heuristic policy")
    if not p.get("heldout") and not force:
        raise ValueError("Evaluate the fitted policy before activation")
    if p.get("heldout") and not p["heldout"]["policy_not_worse"] and not force:
        raise ValueError("Held-out evaluation shows the policy is worse than the heuristic; not activated")
    previous=storage.config(f"router_policy_v3:{mode}")
    if previous:
        history=storage.config(f"router_policy_history:{mode}",[]) or []
        storage.set_config(f"router_policy_history:{mode}",(history+[previous])[-5:])
    p["status"] = "active"
    p["activated"] = time.time()
    storage.set_config(f"router_policy_v3:{mode}", p)
    from .activity import log
    log("training","Validated routing policy activated",{"mode":mode,"version":p["version"]})
    return p


def status(mode, provider_mode="HYBRID_FREE"):
    active = storage.config(f"router_policy_v3:{mode}")
    cand = storage.config(f"router_policy_candidate_v3:{mode}")
    path = storage.workspace_data() / "router-training" / mode / "collection_v3.json"
    rows = json.loads(path.read_text()).get("rows", []) if path.exists() else []
    train_count = sum(r.get("split") == "train" for r in rows)
    from .learning_calibration import readiness,artifact_status
    audit=readiness(mode,provider_mode,rows)
    return {"mode": mode, "can_train": train_count >= 10,
            "can_calibrate": audit["can_reuse"] or audit["can_train"], "calibration_readiness":audit,
            "active": active, "candidate": cand, "collection": storage.config(f"collection:{mode}"),
            "state": "FITTED_ACTIVE" if active and active.get("status") == "active" else "FITTED_NOT_ACTIVE" if cand else "NOT FITTED",
            "provider_calibration":{name:artifact_status(name) for name in ("HYBRID_FREE","LOCAL_ONLY","GEMINI_ONLY")}, "calibration": storage.config("confidence_calibration:" + mode + ":" + provider_mode), "legacy": storage.config("legacy_observations_note")}


def calibrate(mode, rows=None, provider_mode="HYBRID_FREE"):
    """Reconcile the runtime feature calibrator; never fit the unused scalar legacy model."""
    from .learning_calibration import run
    if rows is None:
        path=storage.workspace_data()/"router-training"/mode/"collection_v3.json"
        collection=json.loads(path.read_text()) if path.exists() else {}
        if collection and (collection.get('mode')!=mode or collection.get('provider_mode','HYBRID_FREE')!=provider_mode):
            # Existing global validated provider artifacts remain reusable without a mismatched collection.
            rows=[]
        else:rows=collection.get('rows',[])
    return run(mode,provider_mode,rows)


def rollback(mode):
    history=storage.config("router_policy_history:"+mode,[]) or []
    prior=next((policy for policy in reversed(history) if policy.get("validated") and policy.get("heldout",{}).get("policy_not_worse")),None)
    storage.set_config("router_policy_v3:"+mode,prior)
    return {"active":prior,"restored":"validated previous policy" if prior else "heuristic routing"}
