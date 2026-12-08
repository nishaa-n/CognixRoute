"""Deterministic CSV analysis and file metadata. Never delegated to an LLM."""

import csv
import io
import math
import re
import statistics
import struct
import wave

from . import mathtools, units
from .numparse import fmt, clean_number

MAX_ROWS = 50000


# ------------------------------------------------------------- compatibility
def calculate(expression):
    """Restricted evaluator kept for backwards compatibility."""
    return {"expression": expression, "value": mathtools.safe_eval(expression)}


# ------------------------------------------------------------- CSV
def _num(val):
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    s = re.sub(r"^[₹$€£]", "", s)
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def parse_csv(text):
    if not text.strip():
        raise ValueError("CSV is empty")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    reader = csv.DictReader(io.StringIO(text), dialect=dialect)
    if not reader.fieldnames or any(f is None or not f.strip() for f in reader.fieldnames):
        raise ValueError("CSV header row is missing or has blank column names")
    rows = []
    for i, row in enumerate(reader):
        if i >= MAX_ROWS:
            raise ValueError(f"CSV exceeds {MAX_ROWS} rows")
        if None in row:
            raise ValueError(f"Malformed CSV: row {i + 2} has more fields than the header")
        if not any((v or "").strip() for v in row.values()):
            continue
        rows.append({k.strip(): (v or "").strip() for k, v in row.items()})
    if not rows:
        raise ValueError("CSV has a header but no data rows")
    return [f.strip() for f in reader.fieldnames], rows


def csv_stats(text):
    columns, rows = parse_csv(text)
    return _csv_stats(columns, rows)


def _csv_stats(columns, rows):
    from .csv_analytics import parse_date
    result = {}
    for col in columns:
        vals, missing, nonnum, dates = [], 0, 0, 0
        for r in rows:
            raw = r.get(col, "")
            if not raw:
                missing += 1
                continue
            v = _num(raw)
            if v is None:
                nonnum += 1
                if parse_date(raw) is not None:
                    dates += 1
            else:
                vals.append(v)
        nonempty = len(rows) - missing
        if vals and nonnum == 0:
            kind = "numeric"
        elif nonempty and dates >= max(1, int(0.8 * nonempty)):
            kind = "date"
        elif not vals:
            kind = "text"
        else:
            kind = "mixed"
        info = {"type": kind,
                "missing": missing, "nonnumeric": nonnum, "count": len(vals),
                "unique": len({r.get(col, "") for r in rows if r.get(col, "")})}
        if vals:
            info.update({"sum": clean_number(math.fsum(vals)), "mean": clean_number(statistics.fmean(vals)),
                         "median": clean_number(statistics.median(vals)), "min": clean_number(min(vals)),
                         "max": clean_number(max(vals)),
                         "stdev_sample": clean_number(round(statistics.stdev(vals), 10)) if len(vals) > 1 else None})
        result[col] = info
    return {"rows": len(rows), "column_count": len(columns), "column_names": columns, "columns": result}


def _label_column(columns, info):
    for c in columns:
        if info[c]["type"] == "text":
            return c
    return None


def csv_answer(question, text, name="data.csv"):
    """Resolve the analytical question against the schema, then execute safely."""
    from . import csv_analytics
    columns, rows = parse_csv(text)
    st = _csv_stats(columns, rows)
    return csv_analytics.analyze(question, columns, rows, st, name)


def verify_csv(result, text):
    """Verify computation and that the executed plan matches the requested question."""
    from . import csv_analytics
    columns, rows = parse_csv(text)
    return csv_analytics.verify(result, columns, rows, result["statistics"])


# ------------------------------------------------------------- metadata
def _png_size(raw):
    if raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        return struct.unpack(">II", raw[16:24])
    return None


def _jpeg_size(raw):
    i = 2
    while i < len(raw) - 9:
        if raw[i] != 0xFF:
            i += 1
            continue
        marker = raw[i + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", raw[i + 5:i + 9])
            return w, h
        seg = struct.unpack(">H", raw[i + 2:i + 4])[0]
        i += 2 + seg
    return None


def metadata(name, mime, raw):
    meta = {"filename": name, "type": mime, "size_bytes": len(raw), "size": _human(len(raw))}
    try:
        if mime == "application/pdf":
            from pypdf import PdfReader
            reader=PdfReader(io.BytesIO(raw));meta["pages"] = len(reader.pages)
            info=reader.metadata or {}
            for key in ('Title','Author','CreationDate','ModDate'):
                meta[key.lower()]=info.get('/'+key) or 'Unavailable (not present in PDF metadata)' 
        elif mime == "text/csv":
            cols, rows = parse_csv(raw.decode("utf-8-sig"))
            meta.update({"rows": len(rows), "columns": len(cols), "column_names": cols})
        elif mime == "image/png":
            s = _png_size(raw)
            meta.update({"width": s[0], "height": s[1]} if s else {"dimensions": "unreadable"})
        elif mime == "image/jpeg":
            s = _jpeg_size(raw)
            meta.update({"width": s[0], "height": s[1]} if s else {"dimensions": "unreadable"})
        elif mime == "audio/wav":
            with wave.open(io.BytesIO(raw)) as w:
                meta.update({"duration_s": round(w.getnframes() / w.getframerate(), 3), "sample_rate": w.getframerate(),
                             "channels": w.getnchannels()})
        elif mime == "audio/mpeg":
            from mutagen.mp3 import MP3
            audio=MP3(io.BytesIO(raw));meta.update(duration_s=audio.info.length,sample_rate=audio.info.sample_rate,channels=audio.info.channels)
        elif mime == "text/plain":
            text = raw.decode("utf-8-sig", errors="replace")
            meta.update({"characters": len(text), "words": len(text.split()), "lines": text.count("\n") + 1})
    except Exception as e:  # malformed file: report, never crash
        meta["error"] = f"Could not read {mime} structure: {type(e).__name__}"
    return meta


def _human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


# ------------------------------------------------------------- self tests
def functional_self_test(details=False):
    """Real functional checks used by the registry; never import-only."""
    import time
    out = {}
    measurements = {}
    def check(name, fn):
        started = time.perf_counter()
        try:
            out[name] = bool(fn())
        except Exception:
            out[name] = False
        measurements[name] = {"ok": out[name], "latency_ms": round((time.perf_counter()-started)*1000, 4), "at": time.time(), "test": "functional input/output check", "external_api_calls": 0}

    check("calculator", lambda: mathtools.run("arithmetic", "12*13")["value"] == 156
          and abs(mathtools.run("compound_interest", "₹50,000 at 8% for 5 years compounded annually")["value"] - 23466.40) < 0.01)
    check("conversion", lambda: units.run("Convert 5 km to m")["value"] == 5000)
    check("csv", lambda: csv_stats("Month,Sales\nJan,10\nFeb,20\n")["columns"]["Sales"]["sum"] == 30)
    check("metadata", lambda: metadata("x.csv", "text/csv", b"a,b\n1,2\n")["rows"] == 1)
    return measurements if details else out

def media_tokens(attachment):
    """Conservative planning estimate; actual provider usage remains authoritative.
    Audio: 32 tokens/s with 25% headroom (Google audio documentation).
    Images: conservative 1024 tokens per 768px tile plus 256 overhead.
    """
    mime=attachment['mime'];raw=attachment['payload']
    info=metadata(attachment['name'],mime,raw)
    if info.get('error'):raise ValueError('Attachment structure could not be validated')
    if mime.startswith('audio/'):
        duration=info.get('duration_s')
        if duration is None or duration<=0:raise ValueError('Audio has no readable duration or no samples')
        return {'input_tokens':math.ceil(duration*40)+64,'audio_tokens':math.ceil(duration*40)+64,'basis':'duration × 32 audio tokens/s with 25% headroom + overhead'}
    if mime.startswith('image/'):
        width,height=info.get('width'),info.get('height')
        if not width or not height:raise ValueError('Image dimensions could not be validated')
        if width*height>40000000:raise ValueError('Image maximum: 40 megapixels')
        return {'input_tokens':math.ceil(width/768)*math.ceil(height/768)*1024+256,'audio_tokens':0,'basis':'conservative image tile estimate; actual tokenization is model-dependent'}
    return {'input_tokens':len(raw)//3,'audio_tokens':0,'basis':'byte upper estimate'}
