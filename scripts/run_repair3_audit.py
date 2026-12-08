#!/usr/bin/env python3
"""Functional Repair 3: Core Inference, Intelligent Routing, and Failure Recovery Audit."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import main as app_main  # noqa: E402


def _run_case(client: TestClient, name: str, prompt: str, mode: str = "sandbox", budget: dict | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    payload: dict[str, Any] = {"prompt": prompt, "mode": mode, "provider_mode": "HYBRID_FREE"}
    if budget:
        payload["budget"] = budget
    r = client.post("/api/runs", json=payload)
    if r.status_code != 202:
        return {"case": name, "status": "FAIL" if r.status_code >= 500 else "PASS_REJECTED", "http": r.status_code, "detail": r.text[:160]}
    run_id = r.json()["id"]
    # Poll run completion
    for _ in range(40):
        g = client.get(f"/api/runs/{run_id}")
        data = g.json()
        if data.get("status") in ("completed", "failed", "cancelled"):
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "case": name,
                "status": "PASS" if data.get("status") == "completed" else "FAIL",
                "run_status": data.get("status"),
                "selected_route": data.get("route", {}).get("pathway"),
                "termination": data.get("termination_reason"),
                "ai_calls": data.get("ai_calls"),
                "tool_calls": data.get("tool_calls"),
                "latency_ms": lat,
                "answer_preview": str(data.get("answer", ""))[:100],
            }
        time.sleep(0.05)
    return {"case": name, "status": "FAIL", "error": "timeout_polling"}


def main() -> None:
    client = TestClient(app_main.app)
    cases = [
        ("arithmetic", "Calculate 12 * 13"),
        ("compound_interest", "Calculate compound interest on $1000 at 5% annual rate for 3 years"),
        ("unit_conversion", "Convert 5 km to meters"),
        ("summarization", "Summarize: CognixRoute routes queries across local tools and free-tier models."),
        ("general_knowledge", "What is the capital of Japan?"),
        ("sql_vs_nosql", "Compare SQL and NoSQL databases."),
        ("python_prog", "Write a Python function to check if a string is a palindrome."),
        ("multi_step_reasoning", "If a server handles 120 req/s and latency doubles under 2x load, what happens?"),
        ("ambiguous_request", "Help me with it."),
        ("budget_1_call", "Explain quantum entanglement and verify.", {"max_model_calls": 1}),
    ]
    results = [_run_case(client, n, p, budget=b[0] if b else None) for n, p, *b in cases]

    # Empty prompt check
    r_empty = client.post("/api/runs", json={"prompt": "   ", "mode": "sandbox"})
    results.append({"case": "invalid_empty_prompt", "status": "PASS" if r_empty.status_code in (400, 422) else "FAIL", "http": r_empty.status_code})

    # Image upload check (must be rejected since Live Camera is removed)
    r_img = client.post("/api/uploads", files={"file": ("test.png", b"\x89PNG\r\n\x1a\n", "image/png")})
    results.append({"case": "removed_image_upload", "status": "PASS" if r_img.status_code == 400 else "FAIL", "http": r_img.status_code})

    out_dir = ROOT / "docs" / "results" / "functional_repair3"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "repair3_audit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
