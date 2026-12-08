"""Routing-policy workflow: collect -> fit -> evaluate -> activate (and calibrate / reset / status).

python -m scripts.routing_workflow collect --mode sandbox
python -m scripts.routing_workflow fit --mode sandbox
python -m scripts.routing_workflow evaluate --mode sandbox
python -m scripts.routing_workflow activate --mode sandbox
Live collection makes real provider calls: add --allow-live after checking quota.
"""

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from backend.app.configuration import load_environment
load_environment()
from backend.app import learning, providers, storage  # noqa: E402


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["collect", "fit", "evaluate", "activate", "calibrate", "status", "reset"])
    p.add_argument("--mode", choices=["sandbox", "live"], default="sandbox")
    p.add_argument("--provider-mode",choices=["HYBRID_FREE","LOCAL_ONLY","GEMINI_ONLY"],default="HYBRID_FREE")
    p.add_argument("--limit", type=int, help="Only the first N routing cases")
    p.add_argument("--allow-live", action="store_true")
    a = p.parse_args()
    storage.init()
    providers.reload_env()
    if a.action == "collect":
        if a.mode == "live" and a.provider_mode!="LOCAL_ONLY" and not a.allow_live:
            p.error("Live collection calls real models for every feasible route family. Add --allow-live.")
        r = await learning.collect(a.mode, provider_mode=a.provider_mode, limit=a.limit, on_progress=lambda d, t: print(f"  case {d}/{t}", flush=True))
        print(f"{len(r['rows'])} graded route executions saved to data/router-training/{a.mode}/collection_v3.json")
    elif a.action == "fit":
        r = learning.fit(a.mode)
        print(json.dumps({k: r[k] for k in ("kind", "status", "training_samples", "validation_samples", "validation", "limitations")}, indent=2))
    elif a.action == "evaluate":
        print(json.dumps(learning.evaluate(a.mode), indent=2))
    elif a.action == "activate":
        print("Activated:", learning.activate(a.mode)["kind"])
    elif a.action == "calibrate":
        print(json.dumps(learning.calibrate(a.mode), indent=2))
    elif a.action == "status":
        s = learning.status(a.mode)
        print(s["state"], json.dumps(s["collection"]))
    else:
        storage.set_config("router_policy_v3:" + a.mode, None)
        storage.set_config("router_policy_candidate_v3:" + a.mode, None)
        print("Cleared policies for", a.mode)
    if providers.client:
        await providers.client.aclose()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except ValueError as e:
        raise SystemExit(str(e))
