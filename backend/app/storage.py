"""SQLite persistence, migrations (with automatic backup), observations and hybrid retrieval."""

import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import time
import uuid
from collections import OrderedDict
from contextvars import ContextVar
from pathlib import Path

RECORD_OBSERVATIONS = ContextVar("record_observations", default=True)
RETRIEVE_CACHE_ENABLED = ContextVar("retrieve_cache_enabled", default=True)
_RETRIEVE_CACHE: OrderedDict = OrderedDict()
SCHEMA_VERSION = 3
from .configuration import PROJECT_ROOT

DATA = Path(os.getenv("NEUROROUTE_DATA", str(PROJECT_ROOT / "data")))
DATA.mkdir(parents=True, exist_ok=True)
DB = DATA / "neuroroute.db"


def db():
    c = sqlite3.connect(DB, timeout=15)
    c.row_factory = sqlite3.Row
    return c


def _backup():
    if DB.exists() and DB.stat().st_size > 0:
        dest = DATA / "backups"
        dest.mkdir(exist_ok=True)
        target = dest / f"neuroroute-pre-v{SCHEMA_VERSION}-{time.strftime('%Y%m%d-%H%M%S')}.db"
        src = sqlite3.connect(DB)
        out = sqlite3.connect(target)
        with out:
            src.backup(out)
        src.close()
        out.close()
        return str(target)
    return None


def init():
    with db() as c:
        c.executescript("""PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS traces(id TEXT PRIMARY KEY, mode TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP, payload TEXT);
        CREATE INDEX IF NOT EXISTS trace_mode ON traces(mode,created);
        CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY,name TEXT,payload TEXT);
        CREATE TABLE IF NOT EXISTS attachments(id TEXT PRIMARY KEY,name TEXT,mime TEXT,payload BLOB);
        CREATE TABLE IF NOT EXISTS observations(mode TEXT,component TEXT,category TEXT,ms REAL,success INTEGER);
        CREATE TABLE IF NOT EXISTS config(key TEXT PRIMARY KEY,value TEXT);
        CREATE TABLE IF NOT EXISTS feedback(id TEXT PRIMARY KEY,trace_id TEXT,payload TEXT);
        CREATE TABLE IF NOT EXISTS activity_events(id TEXT PRIMARY KEY,kind TEXT,title TEXT,created REAL,details TEXT);
        CREATE TABLE IF NOT EXISTS document_files(id TEXT PRIMARY KEY, mime TEXT, raw BLOB, metadata TEXT);
        CREATE TABLE IF NOT EXISTS benchmarks(id TEXT PRIMARY KEY,mode TEXT,payload TEXT);
        """)
        version = c.execute("PRAGMA user_version").fetchone()[0]
    if version < SCHEMA_VERSION:
        backup = _backup() if version < SCHEMA_VERSION and _has_rows() else None
        with db() as c:
            cols = {r[1] for r in c.execute("PRAGMA table_info(documents)")}
            for col, typ in (("sha256", "TEXT"), ("created", "TEXT"), ("size", "INTEGER")):
                if col not in cols:
                    c.execute(f"ALTER TABLE documents ADD COLUMN {col} {typ}")
            cols = {r[1] for r in c.execute("PRAGMA table_info(attachments)")}
            if "created" not in cols:
                c.execute("ALTER TABLE attachments ADD COLUMN created TEXT")
            c.executescript("""
            CREATE TABLE IF NOT EXISTS observations_v2(
              id INTEGER PRIMARY KEY AUTOINCREMENT, mode TEXT, created REAL, trace_id TEXT, intent TEXT, intent_group TEXT,
              complexity REAL, category TEXT, route TEXT, route_family TEXT, tier TEXT, model TEXT, profile TEXT,
              outcome TEXT, verified INTEGER, correct INTEGER, latency_ms REAL, model_calls INTEGER, tool_calls INTEGER,
              tokens INTEGER, cost REAL, failure_category TEXT, source TEXT);
            CREATE INDEX IF NOT EXISTS obs2_mode ON observations_v2(mode, intent_group, route_family);
            """)
            legacy_rows = c.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
            c.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        # Legacy observations mixed planner failures with model latency; keep, but mark as legacy, never learn from them.
        if legacy_rows:
            set_config("legacy_observations_note", {"rows": legacy_rows,
                                                    "reason": "pre-v3 rows mix failed planner executions with latency; excluded from learning"})
        if backup:
            set_config("last_migration_backup", backup)
    with db() as c:
        for table in ("traces", "documents", "attachments", "activity_events", "observations_v2"):
            cols = {r[1] for r in c.execute(f"PRAGMA table_info({table})")}
            if "owner_id" not in cols:
                c.execute(f"ALTER TABLE {table} ADD COLUMN owner_id TEXT NOT NULL DEFAULT '__local__'")
            c.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_owner ON {table}(owner_id)")
        obs_cols = {r[1] for r in c.execute("PRAGMA table_info(observations_v2)")}
        for col, typ in (("confidence_features", "TEXT"), ("verification_status", "TEXT")):
            if col not in obs_cols:
                c.execute(f"ALTER TABLE observations_v2 ADD COLUMN {col} {typ}")


def _owner_id():
    from .auth.context import current_owner
    return current_owner()


def _has_rows():
    with db() as c:
        return any(c.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone() for t in ("traces", "documents", "observations", "benchmarks"))


# ------------------------------------------------------------------ config
def workspace_data():
    owner=_owner_id()
    path=DATA if owner=="__local__" else DATA/"workspaces"/owner
    path.mkdir(parents=True,exist_ok=True)
    return path


def _private_config_key(key):
    if _owner_id()!="__local__" and key.startswith(("router_policy", "collection:", "confidence_calibration:", "provider_calibration:", "routing_evaluation:", "policy_history:")):
        return "user:"+_owner_id()+":"+key
    return key


def config(key, default=None):
    key=_private_config_key(key)
    with db() as c:
        r = c.execute("SELECT value FROM config WHERE key=?", (key,)).fetchone()
    return json.loads(r[0]) if r else default


def set_config(key, value):
    key=_private_config_key(key)
    with db() as c:
        c.execute("INSERT OR REPLACE INTO config VALUES(?,?)", (key, json.dumps(value)))


DEFAULT_SETTINGS = {
    "profile": "auto", "threshold": 0.95, "model_calls": 6, "tool_calls": 12, "seconds": 60, "escalations": 2,
    "memory_mb":None, "max_cost": None, "mode": "live", "policy": "validated", "adaptive_learning": True, "retention_days": 30, "theme": "dark",
}


def settings_key():
    owner = _owner_id()
    return "settings" if owner == "__local__" else f"settings:user:{owner}"


def settings():
    return {**DEFAULT_SETTINGS, **(config(settings_key(), {}) or {})}


def save_settings(value):
    set_config(settings_key(), value)


# ------------------------------------------------------------------ traces
SECRET_RE = re.compile(r"(AIza[0-9A-Za-z_\-]{20,}|sk-[A-Za-z0-9]{20,}|(?i:api[_-]?key)\s*[:=]\s*\S+)")


def redact(text):
    return SECRET_RE.sub("[REDACTED]", text) if isinstance(text, str) else text


def save_trace(t):
    payload = json.dumps(t, default=str)
    payload = SECRET_RE.sub("[REDACTED]", payload)
    with db() as c:
        c.execute("INSERT OR REPLACE INTO traces(id,mode,payload,owner_id) VALUES(?,?,?,?)", (t["id"], t["mode"], payload, _owner_id()))


def traces(mode="live", limit=500):
    with db() as c:
        rows = c.execute("SELECT payload, created FROM traces WHERE mode=? AND COALESCE(owner_id,'__local__')=? ORDER BY created DESC, rowid DESC LIMIT ?", (mode, _owner_id(), limit)).fetchall()
    out = []
    for r in rows:
        t = json.loads(r[0])
        t.setdefault("created", r[1])
        t["legacy"] = "engine_version" not in t
        out.append(t)
    return out


def trace(id):
    with db() as c:
        r = c.execute("SELECT payload, created FROM traces WHERE id=? AND COALESCE(owner_id,'__local__')=?", (id, _owner_id())).fetchone()
    if not r:
        return None
    t = json.loads(r[0])
    t.setdefault("created", r[1])
    t["legacy"] = "engine_version" not in t
    return t


def purge_old_traces(days):
    with db() as c:
        c.execute("DELETE FROM traces WHERE created < datetime('now', ?)", (f"-{int(days)} days",))


# ------------------------------------------------------------------ observations
def observe(**row):
    if not RECORD_OBSERVATIONS.get():
        return
    keys = ["owner_id", "mode", "trace_id", "intent", "intent_group", "complexity", "category", "route", "route_family", "tier", "model", "profile",
            "outcome", "verified", "correct", "latency_ms", "model_calls", "tool_calls", "tokens", "cost", "failure_category", "source",
            "confidence_features", "verification_status"]
    row = dict(row)
    row["owner_id"]=_owner_id()
    if isinstance(row.get("confidence_features"), (list, tuple)):
        row["confidence_features"] = json.dumps([float(v) for v in row["confidence_features"]])
    vals = [row.get(k) for k in keys]
    with db() as c:
        c.execute(f"INSERT INTO observations_v2(created,{','.join(keys)}) VALUES(?,{','.join('?' * len(keys))})", [time.time()] + vals)


def observations(mode, source=None):
    q = "SELECT * FROM observations_v2 WHERE mode=? AND owner_id=?"
    args = [mode, _owner_id()]
    if source:
        q += " AND source=?"
        args.append(source)
    with db() as c:
        out = []
        for r in c.execute(q + " ORDER BY id", args):
            d = dict(r)
            if isinstance(d.get("confidence_features"), str):
                try:
                    d["confidence_features"] = json.loads(d["confidence_features"])
                except ValueError:
                    pass
            out.append(d)
        return out


def learning(mode):
    """Grouped statistics. Success latency only from successful executions; failures count toward reliability."""
    with db() as c:
        rows = c.execute(
            """SELECT intent_group, route_family, COUNT(*) samples,
                      SUM(outcome IN ('success','verified')) successes,
                      SUM(verified) verified,
                      SUM(outcome LIKE 'provider_%' OR outcome IN ('timeout')) provider_failures,
                      SUM(outcome IN ('tool_error','planner_error','clarification')) tool_or_planner,
                      SUM(outcome = 'incorrect') incorrect,
                      AVG(CASE WHEN outcome IN ('success','verified') THEN latency_ms END) success_latency_ms,
                      AVG(CASE WHEN outcome IN ('success','verified') THEN tokens END) mean_tokens
               FROM observations_v2 WHERE mode=? AND owner_id=? GROUP BY intent_group, route_family""", (mode,_owner_id())).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["success_rate"] = d["successes"] / d["samples"] if d["samples"] else None
        d["smoothed_success"] = (d["successes"] + 2) / (d["samples"] + 3)  # Beta(2,1) prior
        out.append(d)
    return out


# ------------------------------------------------------------------ documents and hybrid retrieval
STOP = set("""a an the and or of to in on for at by with from as is are was were be been it this that these those what which who whom
how much many does do did can could should would will shall may might according based per please tell me give find our your their its
document documents policy company uploaded attached file pdf provide provided about say says handbook manual guide guideline guidelines report contract agreement specification specifications memo notice
get gets got allowed allow allows permitted entitled receive receives long often employee employees staff people everyone
mention mentioned state stated there any must within""".split())


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower()) if t not in STOP and len(t) > 1]


def _stem(t):
    for suf in ("ments", "ment", "ations", "ation", "ings", "ing", "ies", "es", "s", "ed"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def embed(text):
    """Signed feature hashing over stems and character trigrams (sparse, local, no download)."""
    v = {}
    toks = [_stem(t) for t in tokens(text)]
    feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
    for w in toks:
        p = f"#{w}#"
        feats += [p[i:i + 3] for i in range(len(p) - 2)]
    for f in feats:
        h = int(hashlib.sha256(f.encode()).hexdigest()[:8], 16)
        i = str(h % 4096)
        v[i] = v.get(i, 0) + (1 if h & 4096 else -1)
    norm = math.sqrt(sum(x * x for x in v.values())) or 1
    return {k: x / norm for k, x in v.items()}


def _sections(text):
    """Split page text into (section_title, paragraph) units."""
    units, title = [], None
    for block in re.split(r"\n\s*\n|\n(?=[A-Z][^\n]{0,60}:\s*$)", text):
        lines = [l.strip() for l in block.strip().splitlines() if l.strip()]
        if not lines:
            continue
        if len(lines[0]) <= 60 and (lines[0].endswith(":") or lines[0].isupper() or re.match(r"^(section|\d+(\.\d+)*)\s", lines[0], re.I)):
            title = lines[0].rstrip(":")
            lines = lines[1:]
        for l in lines:
            units.append((title, l))
    return units


def chunk_pages(pages, target=90, overlap=1):
    """Sentence-aware chunks (~target words) with one-sentence overlap, page + section metadata."""
    chunks = []
    for page, text in pages:
        sents = []
        for title, line in _sections(text):
            for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9₹$])", line):
                if s.strip():
                    sents.append((title, s.strip()))
        cur, words = [], 0
        for i, (title, s) in enumerate(sents):
            if cur and cur[-1][0] != title:  # never let a chunk span two sections: citations stay exact
                body = " ".join(x[1] for x in cur)
                chunks.append({"page": page, "section": cur[0][0], "text": body})
                cur, words = [], 0
            cur.append((title, s))
            words += len(s.split())
            if words >= target or i == len(sents) - 1:
                body = " ".join(x[1] for x in cur)
                chunks.append({"page": page, "section": cur[0][0], "text": body})
                cur = cur[-overlap:] if overlap and i != len(sents) - 1 else []
                words = sum(len(x[1].split()) for x in cur)
    for ch in chunks:
        ch["vector"] = embed(ch["text"])
        ch["tokens"] = [_stem(t) for t in tokens(ch["text"])]
    return chunks


def ingest(name, pages, size=None, raw=None, metadata=None, mime=None):
    full = "\n".join(t for _, t in pages)
    if not full.strip():
        raise ValueError("No extractable text; scanned PDFs require OCR, which is not configured")
    sha = hashlib.sha256(full.encode()).hexdigest()
    with db() as c:
        existing = c.execute("SELECT id FROM documents WHERE sha256=? AND owner_id=?", (sha,_owner_id())).fetchone()
        if existing:
            if raw is not None:
                c.execute("INSERT OR REPLACE INTO document_files VALUES(?,?,?,?)",(existing[0],mime,raw,json.dumps(metadata or {})))
            return existing[0]
    chunks = chunk_pages(pages)
    id = uuid.uuid4().hex
    with db() as c:
        c.execute("INSERT INTO documents(id,name,payload,sha256,created,size,owner_id) VALUES(?,?,?,?,datetime('now'),?,?)",
                  (id, name, json.dumps(chunks), sha, size,_owner_id()))
    if raw is not None:
        with db() as c:
            c.execute("INSERT OR REPLACE INTO document_files VALUES(?,?,?,?)", (id,mime,raw,json.dumps(metadata or {})))
    _RETRIEVE_CACHE.clear()
    return id


def documents():
    with db() as c:
        rows = c.execute("SELECT d.*,f.metadata FROM documents d LEFT JOIN document_files f ON d.id=f.id WHERE d.owner_id=?",(_owner_id(),)).fetchall()
    out = []
    for r in rows:
        ch = json.loads(r["payload"])
        out.append({"id": r["id"], "name": r["name"], "chunks": len(ch), "pages": len({x.get("page") for x in ch}),
                    "preview": ch[0]["text"][:240] if ch else "", "metadata":json.loads(r["metadata"]) if r["metadata"] else None, "size":r["size"], "characters":sum(len(x["text"]) for x in ch), "status":"indexed", "created": r["created"] if "created" in r.keys() else None,
                    "sha256": (r["sha256"] or "")[:12] if "sha256" in r.keys() else None})
    return out


def document_ids():
    with db() as c:
        return [r[0] for r in c.execute("SELECT id FROM documents WHERE owner_id=?",(_owner_id(),))]


def delete_document(id):
    with db() as c:
        n = c.execute("DELETE FROM documents WHERE id=? AND owner_id=?", (id,_owner_id())).rowcount
        if n:c.execute("DELETE FROM document_files WHERE id=?",(id,))
    if n:
        _RETRIEVE_CACHE.clear()
    return n


def retrieve(query, ids, k=5, min_score=0.12):
    """Hybrid BM25 (stemmed keywords) + hashed-vector cosine. Returns ranked, cited chunks."""
    t0 = time.perf_counter()
    qv = embed(query)
    qt = [_stem(t) for t in tokens(query)]
    corpus = []
    doc_shas = []
    with db() as c:
        for id in ids:
            r = c.execute("SELECT * FROM documents WHERE id=? AND owner_id=?", (id,_owner_id())).fetchone()
            if not r:
                raise ValueError("Document not found")
            doc_shas.append(r["sha256"] or r["id"])
            for idx, ch in enumerate(json.loads(r["payload"])):
                toks = ch.get("tokens") or [_stem(t) for t in tokens(ch["text"])]
                corpus.append((id, r["name"], idx, ch, toks))
    cache_key = (_owner_id(), tuple(ids), tuple(doc_shas), " ".join(query.strip().split()), k, min_score)
    if RETRIEVE_CACHE_ENABLED.get() and cache_key in _RETRIEVE_CACHE:
        _RETRIEVE_CACHE.move_to_end(cache_key)
        cached_hits = [dict(h) for h in _RETRIEVE_CACHE[cache_key]]
        ms = round((time.perf_counter() - t0) * 1000, 2)
        for h in cached_hits:
            h["retrieval_ms"] = ms
        return cached_hits
    if not corpus:
        return []
    N = len(corpus)
    avg = sum(len(x[4]) for x in corpus) / N or 1
    df = {}
    for x in corpus:
        for t in set(x[4]):
            df[t] = df.get(t, 0) + 1
    from .retrieval_semantics import scores as semantic_scores
    semantics,semantic_method=semantic_scores(query,[row[3]["text"] for row in corpus])
    scored = []
    for ci,(id, name, idx, ch, toks) in enumerate(corpus):
        tf = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        bm = 0.0
        for t in set(qt):
            if t in tf:
                idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
                bm += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(toks) / avg))
        cos = sum(v * ch["vector"].get(k_, 0) for k_, v in qv.items())
        coverage = len(set(qt) & set(toks)) / (len(set(qt)) or 1)
        scored.append((bm, cos, coverage, id, name, idx, ch, semantics[ci]))
    max_bm = max(s[0] for s in scored) or 1
    out = []
    for bm, cos, cov, id, name, idx, ch, semantic in scored:
        score = 0.50 * (bm / max_bm if max_bm else 0) + 0.25 * semantic + 0.10 * max(cos, 0) + 0.15 * cov
        if score >= min_score and (bm > 0 or (semantic > 0.32 and cov > 0) or semantic > 0.45):
            sec = f", {ch['section']}" if ch.get("section") else ""
            out.append({"document_id": id, "name": name, "page": ch["page"], "section": ch.get("section"), "chunk": idx,
                        "chunk_id": f"{id[:8]}:{idx}", "text": ch["text"], "relevance": round(score, 4), "bm25": round(bm, 3),
                        "semantic_score":round(semantic,4),"semantic_method":semantic_method,"cosine": round(cos, 4), "term_coverage": round(cov, 3), "citation": f"[{name}" + (f", p. {ch['page']}" if name.lower().endswith(".pdf") and ch.get("page") else "") + f"{sec}]"})
    out.sort(key=lambda x: x["relevance"], reverse=True)
    ms = round((time.perf_counter() - t0) * 1000, 2)
    for h in out:
        h["retrieval_ms"] = ms
    res = out[:k]
    if RETRIEVE_CACHE_ENABLED.get():
        _RETRIEVE_CACHE[cache_key] = [dict(h) for h in res]
        if len(_RETRIEVE_CACHE) > 128:
            _RETRIEVE_CACHE.popitem(last=False)
    return res


def query_terms(query):
    return [_stem(t) for t in tokens(query)]


def idf_rank(terms, ids):
    """Rarest query terms first (by document frequency in selected docs); unseen terms are most specific."""
    df = {t: 0 for t in terms}
    owner = _owner_id()
    with db() as c:
        for id in ids:
            r = c.execute("SELECT payload FROM documents WHERE id=? AND COALESCE(owner_id,'__local__')=?", (id, owner)).fetchone()
            if r:
                for ch in json.loads(r[0]):
                    toks = set(ch.get("tokens") or [])
                    for t in terms:
                        df[t] += t in toks
    return sorted(terms, key=lambda t: df[t]), df
