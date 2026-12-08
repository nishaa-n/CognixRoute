"""Collect additional bounded free-tier API observations (train + challenging val/test) and refit."""
import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import api_performance_training as apt


def challenging_cases():
    rows = [
        # Challenging independently provable validation cases (disjoint families from train/test)
        ("val_modpow", "validation", "reasoning", "Find the remainder when 7**19 is divided by 11.", pow(7, 19, 11)),
        ("val_perm", "validation", "reasoning", "How many distinct 4-letter arrangements without repetition can be made from the letters of ANCHOR?", 6 * 5 * 4 * 3),
        ("val_pipes", "validation", "reasoning", "Pipe A fills a tank in 12 hours, Pipe B fills it in 18 hours, and Drain C empties it in 36 hours. If all three are open together, how many hours does it take to fill the tank?", 9),
        ("val_venn", "validation", "reasoning", "In a group of 35 students, 22 study math, 18 study physics, and 7 study both. How many students study neither?", 2),
        ("val_area_conv", "validation", "factual", "Convert 2.5 square meters to square centimeters.", 25000),
        ("val_primes", "validation", "reasoning", "What is the sum of all prime numbers strictly between 20 and 45?", 23 + 29 + 31 + 37 + 41 + 43),
        ("val_doc_diff", "validation", "document", "QUESTION: What is the difference in INR between the executive travel cap and standard travel cap?\nEVIDENCE:\n[travel.txt] Standard travel cap is INR 2400. Executive travel cap is INR 5800. International per diem is INR 4100.", 3400),
        ("val_sequence", "validation", "reasoning", "Find the 12th term of the arithmetic sequence starting at 7 with common difference 6.", 7 + 11 * 6),
        # Challenging test cases (disjoint families from train/validation)
        ("test_modpow", "test", "reasoning", "Find the remainder when 5**17 is divided by 13.", pow(5, 17, 13)),
        ("test_comb", "test", "reasoning", "How many ways can a committee of 3 people be chosen from 8 people?", math.comb(8, 3)),
        ("test_work", "test", "reasoning", "Worker A finishes a job in 10 hours and Worker B finishes it in 15 hours. Working together, how many hours do they take?", 6),
        ("test_area_conv", "test", "factual", "Convert 3.2 square meters to square centimeters.", 32000),
        ("test_primes", "test", "reasoning", "What is the sum of all prime numbers strictly between 10 and 30?", 11 + 13 + 17 + 19 + 23 + 29),
    ]
    out = []
    for fam, split, purpose, q, val in rows:
        out.append({
            "id": f"api-{fam}-0",
            "family": fam,
            "split": split,
            "prompt": q,
            "purpose": purpose,
            "expected": {"type": "numeric", "value": float(val), "tolerance": 1e-6},
            "validated": True,
            "validation_basis": "Exact integer/combinatorial/modular arithmetic reference",
            "required_capabilities": ["retrieval"] if purpose == "document" else ["generation"],
            "risk": "low",
            "complexity": "moderate" if purpose == "reasoning" else "simple",
        })
    return out


async def run_collection(out: Path, merge_paths: list[Path], max_per_provider: int = 16, interval: float = 7.0, wall_seconds: float = 420.0, train_only: bool = False, target_providers: tuple[str, ...] = ("gemini", "groq", "openrouter")):
    from backend.app.configuration import load_environment
    load_environment()
    os.environ["NEUROROUTE_DATA"] = tempfile.mkdtemp(prefix="cognix-api-cal-")
    os.environ["FREE_TIER_ONLY"] = "true"
    for p in ("GEMINI", "GROQ"):
        key = os.getenv(p + "_API_KEY", "")
        if key:
            os.environ[p + "_FREE_PLAN_CONFIRMED"] = "true"
            os.environ[p + "_FREE_PLAN_FINGERPRINT"] = hashlib.sha256(key.encode()).hexdigest()[:12]

    from backend.app import benchmarks, cloud_providers, evidence, providers, storage
    storage.init()
    providers.PROVIDER_MODE.set("HYBRID_FREE")
    await cloud_providers.discover(force=True)
    discovery = await providers.discover_models(force=True)
    gemini_ids = {m["id"] for m in discovery.get("models", []) if "generateContent" in m.get("methods", [])}
    configured = providers.all_models()

    selected = {}
    for prov in target_providers:
        cands = [m for m in configured if providers.provider_name(m) == prov]
        elig = []
        for m in cands:
            ok, _ = providers.availability(m)
            if prov == "gemini" and m not in gemini_ids:
                ok = False
            if ok:
                elig.append(m)
        if elig:
            if prov == "openrouter":
                selected[prov] = next((m for m in elig if "liquid" in m.lower()), elig[0])
            else:
                selected[prov] = elig[0]

    prior_obs = []
    for mp in merge_paths:
        if mp.exists():
            prior_obs.extend(json.loads(l) for l in mp.read_text().splitlines() if l.strip())

    # Deduplicate prior observations by (case_id, model, created_at)
    seen_prior = set()
    dedup_prior = []
    for r in prior_obs:
        k = (r.get("case_id"), r.get("model"), r.get("created_at"))
        if k not in seen_prior:
            seen_prior.add(k)
            dedup_prior.append(r)

    checkpoint = out / "new_api_observations.jsonl"
    new_obs = [json.loads(l) for l in checkpoint.read_text().splitlines() if l.strip()] if checkpoint.exists() else []
    already_done = {(r["case_id"], r["model"]) for r in dedup_prior + new_obs}

    # Build target list: extra train cases (i>=2 from apt.cases()) + challenging val & test
    base_train = [c for c in apt.cases() if c["split"] == "train"]
    if train_only:
        ordered_cases = base_train
    else:
        chal = challenging_cases()
        chal_val = [c for c in chal if c["split"] == "validation"]
        chal_test = [c for c in chal if c["split"] == "test"]
        # Interleave train (8) + val (5) + test (3) per provider within max_per_provider=16
        ordered_cases = []
        ti, vi, tei = 0, 0, 0
        while ti < len(base_train) or vi < len(chal_val) or tei < len(chal_test):
            for _ in range(2):
                if ti < len(base_train):
                    ordered_cases.append(base_train[ti]); ti += 1
            if vi < len(chal_val):
                ordered_cases.append(chal_val[vi]); vi += 1
            if tei < len(chal_test):
                ordered_cases.append(chal_test[tei]); tei += 1

    started = time.monotonic()
    max_tokens = 384
    for prov, model in selected.items():
        count = 0
        cooldown = False
        for c in ordered_cases:
            if count >= max_per_provider or time.monotonic() - started >= wall_seconds or cooldown:
                break
            if (c["id"], model) in already_done:
                continue
            attempts = 0
            async def attempt():
                nonlocal attempts, count
                if count >= max_per_provider:
                    raise RuntimeError("Hard provider cap reached")
                attempts += 1
                count += 1
            begin = time.perf_counter()
            r = {
                **c, "case_id": c["id"], "provider": prov, "model": model, "created_at": time.time(),
                "answer": "", "correct": False, "evaluated": True, "verified": False,
                "tokens": None, "estimated_cost_usd": None, "status": "failed", "error_category": None,
                "max_output_tokens": max_tokens,
                "system_prompt_sha256": hashlib.sha256(providers.system_prompt(c["purpose"]).encode()).hexdigest(),
            }
            try:
                resp = await providers.generate(model, c["prompt"], purpose=c["purpose"], max_tokens=max_tokens, deadline=time.monotonic() + 25, max_retries=0, on_attempt=attempt)
                r["finish_reason"] = resp.get("finish_reason")
                r["answer"] = resp["text"]
                r["tokens"] = resp.get("usage", {}).get("totalTokenCount")
                r["usage"] = resp.get("usage", {})
                r["estimated_cost_usd"] = resp.get("cost")
                r["status"] = "completed"
                grade = benchmarks.grade({"prompt": c["prompt"], "expected": c["expected"]}, {"answer": r["answer"], "status": "completed"})
                r["correct"] = bool(grade["correct"])
                r["grading"] = grade
                r["reference_check_passed"] = r["correct"]
                if c["purpose"] == "document":
                    import re
                    label = re.search(r"\[[^\]]+\]", c["prompt"]).group(0)
                    text = c["prompt"].split(label, 1)[1]
                    g = evidence.verify_grounding(r["answer"], [{"citation": label, "text": text}])
                    r["verification"] = g
                    r["verified"] = bool(g["passed"] and r["correct"])
            except Exception as err:
                r["error_category"] = getattr(err, "category", type(err).__name__)
                r["status"] = "timeout" if "timeout" in r["error_category"].lower() else "failed"
                r["error"] = "Provider request did not complete; see error_category"
                cooldown = True
            r["attempts"] = attempts
            r["duration_ms"] = round((time.perf_counter() - begin) * 1000, 3)
            with checkpoint.open("a") as f:
                f.write(json.dumps(r, allow_nan=False) + "\n")
            new_obs.append(r)
            already_done.add((c["id"], model))
            print(prov, c["split"], c["id"], r["status"], r["correct"], round(r["duration_ms"]), "ms", flush=True)
            if not cooldown:
                await asyncio.sleep(interval)

    all_rows = dedup_prior + new_obs
    audited = apt.audit_observations(all_rows, out)
    report = apt.fit(audited, out)
    print("=== CALIBRATION FIT REPORT ===")
    print(json.dumps({
        "split_counts": report["split_counts"],
        "models": report["models"],
        "answer_calibration": report["answer_calibration"],
    }, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "docs/results/api_performance_phase3/calibration_collection")
    p.add_argument("--max-per-provider", type=int, default=16)
    p.add_argument("--interval", type=float, default=7.0)
    p.add_argument("--wall-seconds", type=float, default=420.0)
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--providers", default="gemini,groq,openrouter")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    merge_paths = [
        ROOT / "backend/app/artifacts/experimental_colab/audited_api_observations.jsonl",
    ]
    target_providers = tuple(x.strip() for x in args.providers.split(",") if x.strip())
    asyncio.run(run_collection(args.output, merge_paths, args.max_per_provider, args.interval, args.wall_seconds, train_only=args.train_only, target_providers=target_providers))


if __name__ == "__main__":
    main()
