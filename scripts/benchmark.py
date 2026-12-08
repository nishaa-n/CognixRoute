"""Run a paired adaptive-vs-fixed benchmark from the command line.

python -m scripts.benchmark --mode sandbox --dataset smoke_v3
python -m scripts.benchmark --mode live --dataset smoke_v3 --baseline fixed_medium --allow-live
"""

import argparse
import asyncio
import json
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)
from backend.app import benchmarks, providers, storage  # noqa: E402


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["live", "sandbox"], default="sandbox")
    p.add_argument("--dataset", default="smoke_v3")
    p.add_argument("--baseline", default="fixed_medium")
    p.add_argument("--profile", default="auto")
    p.add_argument("--count", type=int)
    p.add_argument("--categories", nargs="*")
    p.add_argument("--output")
    p.add_argument("--allow-live", action="store_true", help="Acknowledge real provider calls and quota use")
    a = p.parse_args()
    if a.mode == "live" and not a.allow_live:
        p.error("Live benchmarks call real models. Add --allow-live after checking quota (see benchmarks estimate).")
    storage.init()
    providers.reload_env()
    print(json.dumps(benchmarks.estimate(a.dataset, a.count, a.categories, a.baseline, a.mode), indent=2))
    id = uuid.uuid4().hex
    benchmarks.RUNS[id] = {"id": id, "mode": a.mode, "status": "running", "completed": 0, "total": 0, "rows": []}
    await benchmarks.run(id, a.mode, a.profile, a.dataset, a.count, a.categories, a.baseline)
    r = benchmarks.RUNS[id]
    out = Path(a.output or f"docs/results/benchmark-{a.mode}-{a.dataset}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2, default=str))
    print(json.dumps(r.get("summary"), indent=2))
    print("status:", r["status"], "| saved", out)
    if providers.client:
        await providers.client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
