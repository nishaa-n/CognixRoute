"""Small, supervised routing-policy fit. No language-model weights are trained."""

import asyncio
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from . import storage, routing, providers
from .schemas import Request, Budget
from .execution import Execution


def dataset(path):
    raw = Path(path).read_bytes()
    cases = json.loads(raw)
    seen = set()
    prompts = set()
    for case in cases:
        if (
            case.get("split") not in ("train", "test")
            or not case.get("expected")
            or not case.get("prompt")
        ):
            raise ValueError(
                "Every case needs split, prompt, expected, and a unique id"
            )
        if case.get("id") in seen or case["prompt"].strip().lower() in prompts:
            raise ValueError("Duplicate case ID or prompt across splits")
        seen.add(case["id"])
        prompts.add(case["prompt"].strip().lower())
    if {c["split"] for c in cases} != {"train", "test"}:
        raise ValueError("Both train and test splits are required")
    return cases, hashlib.sha256(raw).hexdigest()


def grade(case, trace):
    """Transparent automatic label. Numeric/text match is a proxy, not semantic truth."""
    if trace["status"] != "completed":
        return {"correct": False, "method": "execution_not_completed"}
    answer = trace["answer"].replace(",", "")
    expected = case["expected"]
    if case.get("numeric"):
        numbers = [float(x) for x in re.findall(r"(?<!\w)-?\d+(?:\.\d+)?", answer)]
        tolerance = case.get("tolerance", 0.01)
        passed = any(
            math.isclose(v, float(expected), rel_tol=1e-5, abs_tol=tolerance)
            for v in numbers
        )
        return {"correct": passed, "method": "numeric_answer_presence_proxy"}
    passed = bool(
        re.search(r"(?<!\w)" + re.escape(str(expected)) + r"(?!\w)", answer, re.I)
    )
    return {"correct": passed, "method": "expected_phrase_presence_proxy"}


async def execute_case(case, mode, candidate=None, baseline=False):
    ids = []
    if case.get("document"):
        ids = [storage.ingest(case["id"] + ".txt", [(1, case["document"])])]
    try:
        req = Request(
            prompt=case["prompt"],
            mode=mode,
            profile="auto",
            candidate=candidate,
            baseline=baseline,
            document_ids=ids,
            budget=Budget(model_calls=6, escalations=1, seconds=60),
        )
        execution = Execution(req)
        # Evaluation outcomes must not mutate the routing policy or heuristic memory.
        token = storage.RECORD_OBSERVATIONS.set(False)
        try:
            await execution.run()
        finally:
            storage.RECORD_OBSERVATIONS.reset(token)
        if execution.trace["status"] == "cancelled":
            raise asyncio.CancelledError()
        t = execution.trace
        result = {
            "case_id": case["id"],
            "split": case["split"],
            "prompt": case["prompt"],
            "category": t.get("analysis", {}).get("category", "unknown"),
            "candidate": candidate,
            "arm": "fixed" if baseline else "adaptive",
            "trace_id": t["id"],
            "answer": t["answer"],
            "status": t["status"],
            "termination": t.get("termination"),
            "latency_ms": t["duration_ms"],
            "cost": t["cost"],
            "tokens": t["tokens"],
            "model_calls": t["model_calls"],
            "escalations": t["escalations"],
            "selected_route": t["plans"][0]["id"] if t["plans"] else None,
            "complexity_score": t.get("analysis", {}).get("score", 0),
            "planned_model_calls": (
                sum(n["component"] in providers.TIERS for n in t["plans"][0]["nodes"])
                if t["plans"]
                else 0
            ),
            "planned_tool_calls": (
                sum(
                    n["component"] not in providers.TIERS
                    and n["component"] != "assessor"
                    for n in t["plans"][0]["nodes"]
                )
                if t["plans"]
                else 0
            ),
        }
        result.update(grade(case, t))
        return result
    finally:
        with storage.db() as c:
            for id in ids:
                c.execute("DELETE FROM documents WHERE id=?", (id,))


async def collect(cases, mode):
    rows = []
    for case in [c for c in cases if c["split"] == "train"]:
        for tier in providers.TIERS[:3]:
            rows.append(await execute_case(case, mode, candidate=tier))
    return rows


def fit(collection):
    if collection.get("purpose") != "train_collection" or not collection.get("rows"):
        raise ValueError("Expected a nonempty training collection")
    mode = collection["mode"]
    rows = collection["rows"]
    if mode not in ("sandbox", "live") or any(r["split"] != "train" for r in rows):
        raise ValueError(
            "Only training-split rows from one declared mode may be fitted"
        )
    groups = defaultdict(list)
    for r in rows:
        groups[(r["candidate"], r["category"])].append(r)
    observations = [
        {
            "component": tier,
            "category": cat,
            "samples": len(items),
            "success_rate": statistics.mean(r["correct"] for r in items),
            "latency_ms": statistics.mean(r["latency_ms"] for r in items),
        }
        for (tier, cat), items in sorted(groups.items())
    ]
    # Small explicit grid. Score external expected-answer matches against normalized
    # measured latency and relative call demand. USD penalty only if all prices exist.
    trials = []
    by_case = defaultdict(list)
    for r in rows:
        by_case[r["case_id"]].append(r)
    for weights in routing.WEIGHTS.values():
        if weights in [t["weights_tuple"] for t in trials]:
            continue
        chosen = []
        for choices in by_case.values():
            viable = [r for r in choices if r["selected_route"] == r["candidate"]]
            if not viable:
                continue

            def utility(r):
                o = next(
                    o
                    for o in observations
                    if o["component"] == r["candidate"]
                    and o["category"] == r["category"]
                )
                component = next(
                    c for c in providers.registry(mode) if c["id"] == r["candidate"]
                )
                q = (
                    component["prior_quality"] * 5 + o["success_rate"] * o["samples"]
                ) / (5 + o["samples"])
                lat = (
                    component["prior_latency_ms"] * 5 + o["latency_ms"] * o["samples"]
                ) / (5 + o["samples"])
                lat = lat * r["planned_model_calls"] + r["planned_tool_calls"] * 10
                resource = component["relative_cost"] / 4
                return (
                    weights[0] * q
                    - weights[1] * resource
                    - weights[2] * min(lat / 10000, 1)
                    - max(0, r["complexity_score"] - q) * 0.3
                )

            chosen.append(max(viable, key=utility))
        if not chosen:
            raise ValueError(
                "No selected training routes; configure models and inspect collection errors"
            )
        # Accuracy first, then measured relative latency and calls (documented objective).
        accuracy = statistics.mean(r["correct"] for r in chosen)
        mean_ms = statistics.mean(r["latency_ms"] for r in chosen)
        calls = statistics.mean(r["model_calls"] for r in chosen)
        objective = (
            accuracy
            - 0.05 * (mean_ms / (max(r["latency_ms"] for r in rows) or 1))
            - 0.02 * calls / 6
        )
        trials.append(
            {
                "weights_tuple": weights,
                "training_accuracy_proxy": accuracy,
                "mean_latency_ms": mean_ms,
                "mean_calls": calls,
                "objective": objective,
            }
        )
    winner = max(trials, key=lambda t: t["objective"])
    return {
        "version": 1,
        "mode": mode,
        "dataset_sha256": collection["dataset_sha256"],
        "kind": "supervised_smoothed_routing_policy",
        "model_training": False,
        "label_method": "expected-answer match proxy; human review required",
        "train_case_ids": sorted(by_case),
        "weights": dict(zip(("quality", "cost", "latency"), winner["weights_tuple"])),
        "observations": observations,
        "training_trials": trials,
        "warning": "Small synthetic training set. Training performance is not held-out performance.",
    }


def summary(rows):
    values = [r["latency_ms"] for r in rows]
    costs = [r["cost"] for r in rows]
    return {
        "cases": len(rows),
        "accuracy_proxy": statistics.mean(r["correct"] for r in rows) if rows else None,
        "mean_latency_ms": statistics.mean(values) if values else None,
        "median_latency_ms": statistics.median(values) if values else None,
        "p95_latency_ms": (
            sorted(values)[max(0, math.ceil(0.95 * len(values)) - 1)]
            if values
            else None
        ),
        "cost": sum(costs) if rows and all(c is not None for c in costs) else None,
        "tokens": sum(r["tokens"] for r in rows),
        "model_calls": sum(r["model_calls"] for r in rows),
        "escalations": sum(r["escalations"] for r in rows),
        "failure_rate": (
            statistics.mean(r["status"] != "completed" for r in rows) if rows else None
        ),
    }


async def evaluate(cases, mode, fingerprint):
    policy = storage.config("router_policy:" + mode)
    if not policy or policy["mode"] != mode:
        raise ValueError(
            "Fit this mode first; sandbox policy cannot evaluate live inference"
        )
    if policy["dataset_sha256"] != fingerprint:
        raise ValueError("Dataset changed since fit; collect and fit again")
    tests = [c for c in cases if c["split"] == "test"]
    if set(c["id"] for c in tests) & set(policy["train_case_ids"]):
        raise ValueError("Train/test overlap rejected")
    rows = []
    for i, case in enumerate(tests):
        for baseline in ([False, True] if i % 2 == 0 else [True, False]):
            rows.append(await execute_case(case, mode, baseline=baseline))
    return {
        "purpose": "held_out_evaluation",
        "mode": mode,
        "dataset_sha256": fingerprint,
        "policy": policy,
        "rows": rows,
        "summary": {
            arm: summary([r for r in rows if r["arm"] == arm])
            for arm in ("adaptive", "fixed")
        },
        "limitations": "One pass, small synthetic set, expected-answer matching proxy. No statistical or semantic quality guarantee. Sandbox cannot establish live gains.",
    }
