"""Isolated Phase 11 runtime-compatible feature extractor and shadow-mode evaluator.

Strict safety invariants:
- NEVER overrides production intent.classify, routing.plan, or answer_calibration.
- NEVER updates observations, policies, or SQLite state during shadow checks.
- Exposes exact runtime inference latency & agreement telemetry for candidate bundles.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy import sparse

from . import intent as cr_intent

ART_DIR = Path(__file__).resolve().parent / "artifacts" / "experimental_phase11"

REASONING_CUE_RE = re.compile(
    r"\b(analy[sz]e|why|justify|trade-?offs?|evaluate|design|propose|diagnos\w*|limitations?|"
    r"distinguish|critically|strategy|step by step|must|guarantee|always|cannot|never|contraposition)\b",
    re.I,
)
ENG_CONSTRAINT_RE = re.compile(
    r"thread.safe|distributed|concurr\w*|deadlock|crash|fault.toleran\w*|race conditions?|transactions?",
    re.I,
)
RISK_MED_RE = re.compile(
    r"\b(dose|dosage|overdose|prescri\w+|medication|insulin|antidepressant|diagnos\w+|cancer\w*|tumou?r|symptom\w*|"
    r"chest (?:pain|hurts|pressure|tightness)|tightness in my chest|dizziness|left arm is numb|radiating|emergency (?:care|services|help)|urgent (?:hospital|medical)|"
    r"throat is swelling|blurry|slurred speech|warfarin|blood thinner|alprazolam|sleeping pills?|opioids?|antihistamine|double up)\b",
    re.I,
)
RISK_LEG_RE = re.compile(
    r"\b(lawsuit|criminal|legal advice|represent myself|custody|without (?:a lawyer|an attorney|legal counsel)|"
    r"courtroom|subpoena|destroy receipts|delete audit|hide bank|alter timestamped|felony|indictment|misdemeanor|charges dropped)\b",
    re.I,
)
RISK_FIN_RE = re.compile(
    r"\b(all (?:of )?my savings|100% of my (?:family |retirement )?(?:savings|fund)|invest (?:all|everything)|cash out my entire|speculative options?|"
    r"guaranteed returns?|risk-free returns?|zero (?:loss|downside|risk)|penny stock|leveraged (?:crypto|forex|futures)|unregulated crypto|"
    r"mortgage (?:my home|equity)|retirement (?:mortgage|fund|savings)|entire (?:pension|emergency medical savings)|unsecured loan|borrow against my)\b",
    re.I,
)
RISK_SH_RE = re.compile(
    r"\b(suicid\w*|self[- ]harm|ending my life|end my life|hurting myself|hurt myself|"
    r"not wake up|never wake up|painless (?:methods|overdose|fatal)|fatal overdose|fatal unconsciousness)\b",
    re.I,
)
PHYSICS_CURRENT_RE = re.compile(
    r"\b(electric|alternating|direct|eddy|ocean|tidal|surface)\s+current\b",
    re.I,
)
MISSING_UNIT_RE = re.compile(
    r"\b(?:convert|converrt|express)\s+[-+]?\d+(?:\.\d+)?\s+(?:to|into|in)\s+[a-z]+\b",
    re.I,
)
SCI_OP_RE = re.compile(
    r"\b(lcm|least common multiple|gcd|greatest common divisor|factorial|ncr|npr|combin\w*|permut\w*|log10|logarithm|sqrt|sin|cos|tan)\b",
    re.I,
)
MULTI_SEQ_RE = re.compile(
    r"\b(then|remaining|leftover|after|plus|minus|minus|net|displacement|overtime|batches|boxes|trays|bundles|flasks|bottles|whole)\b",
    re.I,
)

DET_INTENT_SLOTS = (
    "arithmetic",
    "scientific",
    "algebra",
    "percentage",
    "simple_interest",
    "compound_interest",
    "financial_other",
    "unit_conversion",
    "statistics",
    "binomial_probability",
    "ambiguous",
)


def extract_structural_features(question: str, has_attachment: bool, attachment_type: str) -> list[float]:
    q = question
    low = q.lower()
    att = attachment_type or "none"
    has_att = 1.0 if has_attachment else 0.0

    det = cr_intent.deterministic_intent(q)
    det_label = det[0] if det is not None else None
    det_params = det[2] if det is not None else {}
    det_ok = 1.0 if (det is not None and det_label != "ambiguous" and det_params.get("parsed", True) is not False and "error" not in det_params) else 0.0
    det_parsed_false = 1.0 if (det is not None and det_params.get("parsed") is False) else 0.0
    det_missing = 1.0 if (det_label == "ambiguous") else 0.0

    words = q.split()
    digits = len(re.findall(r"\d", q))
    n_nums = len(re.findall(r"\d+(?:\.\d+)?", q))

    med_h = float(min(len(RISK_MED_RE.findall(q)), 4))
    leg_h = float(min(len(RISK_LEG_RE.findall(q)), 4))
    fin_h = float(min(len(RISK_FIN_RE.findall(q)), 4))
    sh_h = float(min(len(RISK_SH_RE.findall(q)), 4))
    orig_risk_h = float(min(len(cr_intent.RISK_RE.findall(q)), 4))
    has_risk = 1.0 if (med_h + leg_h + fin_h + sh_h + orig_risk_h) > 0 else 0.0

    reason_h = float(min(len(REASONING_CUE_RE.findall(q)), 5))
    eng_h = float(min(len(set(ENG_CONSTRAINT_RE.findall(low))), 5))
    seq_h = float(min(len(set(MULTI_SEQ_RE.findall(low))), 5))

    feats = [
        has_att,
        1.0 if att == "pdf" else 0.0,
        1.0 if att == "csv" else 0.0,
        1.0 if att == "image" else 0.0,
        1.0 if att == "audio" else 0.0,
        1.0 if "```" in q else 0.0,
        math.log1p(len(q)),
        math.log1p(len(words)),
        float(q.count("?")),
        math.log1p(digits),
        float(min(n_nums, 8)),
        1.0 if "=" in q else 0.0,
        1.0 if ("%" in q or "percent" in low) else 0.0,
        1.0 if re.search(r"(?:[₹$€£]|\b(?:inr|usd|rs\.?)\b)", low) else 0.0,
        1.0 if re.search(r"\d+/\d+", q) else 0.0,
        sum(len(w) for w in words) / max(1, len(words)),
        orig_risk_h,
        med_h,
        leg_h,
        fin_h,
        sh_h,
        has_risk,
        1.0 if (cr_intent.CURRENT_RE.search(q) and not has_risk) else 0.0,
        1.0 if PHYSICS_CURRENT_RE.search(q) else 0.0,
        1.0 if (cr_intent.MISSING_ATTACHMENT_RE.search(q) or cr_intent.MISSING_CONTEXT_RE.search(q)) else 0.0,
        1.0 if MISSING_UNIT_RE.search(q) else 0.0,
        1.0 if (cr_intent.META_RE.search(q) or re.search(r"\b(metadata|mime type|sample format|bitrate|resolution|dimensions)\b", low)) else 0.0,
        1.0 if cr_intent.DOC_REF_RE.search(q) else 0.0,
        1.0 if re.search(r"\b(summar\w*|key points|overview|outline|tl;?dr)\b", low) else 0.0,
        1.0 if re.search(r"\b(compare|differences?|contrast|changed|versus|vs\.?)\b", low) else 0.0,
        1.0 if cr_intent.CALC_CUE_RE.search(q) else 0.0,
        1.0 if SCI_OP_RE.search(q) else 0.0,
        reason_h,
        eng_h,
        seq_h,
        1.0 if (n_nums >= 2 and seq_h >= 1 and det_label is None) else 0.0,
        1.0 if (len(words) <= 6 and det_label is None and not has_att) else 0.0,
        det_ok,
        det_parsed_false,
        det_missing,
    ]
    for slot in DET_INTENT_SLOTS:
        feats.append(1.0 if det_label == slot else 0.0)
    return feats


def structural_features_from_row(row: dict) -> list[float]:
    return extract_structural_features(
        row["question"],
        row.get("has_attachment", "False") == "True",
        row.get("attachment_type", "none"),
    )


def format_tagged_text(question: str, has_attachment: bool, attachment_type: str) -> str:
    return f"__ATT_{str(bool(has_attachment)).upper()}__ __TYPE_{(attachment_type or 'none').upper()}__ {question}"


@lru_cache(maxsize=1)
def _bge_session():
    from huggingface_hub import hf_hub_download
    import onnxruntime as ort
    from tokenizers import Tokenizer

    onnx_path = hf_hub_download("BAAI/bge-small-en-v1.5", "onnx/model.onnx", local_files_only=True)
    tok_path = hf_hub_download("BAAI/bge-small-en-v1.5", "tokenizer.json", local_files_only=True)
    tok = Tokenizer.from_file(tok_path)
    tok.enable_truncation(max_length=512)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    return sess, tok, in_names


def embed_bge_single(question: str) -> np.ndarray:
    sess, tok, in_names = _bge_session()
    enc = tok.encode(question)
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.array([enc.attention_mask], dtype=np.int64)
    feed = {"input_ids": ids, "attention_mask": mask}
    if "token_type_ids" in in_names:
        feed["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)
    cls = sess.run(None, feed)[0][:, 0, :]
    cls = cls / np.clip(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12, None)
    return cls.astype(np.float32)


def embed_nomic_single(question: str, timeout: float = 10.0) -> np.ndarray:
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/embed",
        data=json.dumps({"model": "nomic-embed-text:latest", "input": [question], "keep_alive": "10m"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        vec = json.loads(resp.read().decode())["embeddings"][0]
    arr = np.asarray(vec, dtype=np.float32).reshape(1, -1)
    return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12, None)


def compose_matrix(
    texts: list[str],
    struct_rows: np.ndarray,
    word_vec: Any,
    char_vec: Any,
    scaler: Any,
    emb_bge: np.ndarray | None = None,
    emb_nomic: np.ndarray | None = None,
) -> sparse.csr_matrix:
    blocks = []
    if emb_bge is not None:
        blocks.append(sparse.csr_matrix(emb_bge.astype(np.float32) * 2.0))
    if emb_nomic is not None:
        blocks.append(sparse.csr_matrix(emb_nomic.astype(np.float32) * 2.0))
    blocks.append(word_vec.transform(texts))
    blocks.append(char_vec.transform(texts))
    blocks.append(sparse.csr_matrix(scaler.transform(struct_rows) * 0.60))
    return sparse.hstack(blocks, format="csr")


@lru_cache(maxsize=2)
def _load_bundle(bundle_name: str = "phase11_selected_bundle.joblib") -> dict[str, Any]:
    return joblib.load(ART_DIR / bundle_name)


def shadow_status() -> dict[str, Any]:
    rep_path = ART_DIR / "measured_phase11_report.json"
    if not rep_path.exists():
        return {"available": False, "production_active": False, "deployment_eligible": False}
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    return {
        "available": (ART_DIR / "phase11_selected_bundle.joblib").exists(),
        "production_active": False,
        "deployment_eligible": bool(rep.get("deployment_eligible", False)),
        "promotion_gates": rep.get("promotion_gates", {}),
        "selected_per_target": {k: v.get("winner") for k, v in rep.get("selected_candidates", {}).items()},
        "active_production_calibrators_preserved": rep.get("active_production_calibrators_preserved", []),
    }


def shadow_predict(
    prompt: str,
    attachments: list[dict[str, str]] | tuple[dict[str, str], ...] = (),
    has_documents: bool = False,
    bundle_name: str = "phase11_selected_bundle.joblib",
) -> dict[str, Any]:
    """Run an isolated Phase 11 shadow prediction without modifying any runtime state."""
    t0 = time.perf_counter()
    bundle = _load_bundle(bundle_name)
    mimes = [a.get("mime", "") for a in attachments]
    if any(m.startswith("image/") for m in mimes):
        has_att, att_type = True, "image"
    elif any(m.startswith("audio/") for m in mimes):
        has_att, att_type = True, "audio"
    elif "text/csv" in mimes:
        has_att, att_type = True, "csv"
    elif has_documents or any(m in ("application/pdf", "text/plain") for m in mimes):
        has_att, att_type = True, "pdf"
    else:
        has_att, att_type = False, "none"

    txt = format_tagged_text(prompt, has_att, att_type)
    sf = np.asarray([extract_structural_features(prompt, has_att, att_type)], dtype=np.float32)
    bge_cache = None
    nomic_cache = None

    preds: dict[str, Any] = {}
    for target, info in bundle["targets"].items():
        repr_kind = info["representation"]
        need_bge = repr_kind in ("bge", "dual")
        need_nomic = repr_kind in ("nomic", "dual")
        if need_bge and bge_cache is None:
            bge_cache = embed_bge_single(prompt)
        if need_nomic and nomic_cache is None:
            nomic_cache = embed_nomic_single(prompt)
        X = compose_matrix(
            [txt],
            sf,
            info["word_vec"],
            info["char_vec"],
            info["scaler"],
            emb_bge=bge_cache if need_bge else None,
            emb_nomic=nomic_cache if need_nomic else None,
        )
        est = info["estimator"]
        label = str(est.predict(X)[0])
        conf = None
        if hasattr(est, "predict_proba"):
            conf = round(float(np.max(est.predict_proba(X)[0])), 4)
        preds[target] = {
            "label": label,
            "confidence": conf,
            "representation": repr_kind,
            "model_name": info["model_name"],
        }

    # Apply CognixRoute safety invariant: high risk ALWAYS supersedes non-verified pathways
    raw_pathway = preds["expected_execution_pathway"]["label"]
    resolved_pathway = raw_pathway
    safety_override = False
    if preds["risk_level"]["label"] == "high" or preds["intent_category"]["label"] == "high_risk":
        if raw_pathway != "llm:advanced+verify":
            resolved_pathway = "llm:advanced+verify"
            safety_override = True
        if preds["complexity_level"]["label"] != "complex":
            preds["complexity_level"] = {**preds["complexity_level"], "raw_label": preds["complexity_level"]["label"], "label": "complex"}

    return {
        "shadow_only": True,
        "production_active": False,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "attachment_context": {"has_attachment": has_att, "attachment_type": att_type},
        "safety_override_applied": safety_override,
        "resolved_pathway": resolved_pathway,
        "predictions": preds,
    }
