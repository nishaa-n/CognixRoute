"""Index the original sample documents into the local knowledge base (idempotent: SHA-256 dedup)."""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)
from backend.app import storage  # noqa: E402

storage.init()
for name in ("sample_company_policy.txt", "pilot-operations.txt"):
    path = Path("datasets/samples") / name
    if path.exists():
        print("Indexed:", name, storage.ingest(name, [(1, path.read_text())]))
