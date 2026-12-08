#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${NEUROROUTE_PYTHON:-python3.12}"
if ! command -v "$PYTHON_BIN" >/dev/null; then
  echo "Python 3.11–3.13 is required. Install it, then run bash setup.command again."
  exit 1
fi
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] in [(3,11),(3,12),(3,13)], "Use Python 3.11, 3.12 or 3.13"'
command -v npm >/dev/null || { echo "Install Node.js 20 or newer first."; exit 1; }
node -e 'if(Number(process.versions.node.split(".")[0])<20)process.exit(1)'
if [ ! -f .venv/bin/python ]; then "$PYTHON_BIN" -m venv .venv; fi
.venv/bin/python -m pip install -r backend/requirements.txt
if [ ! -f .env ]; then cp .env.example .env; fi
.venv/bin/python - <<'CONFIG'
from backend.app.configuration import load_environment
configuration = load_environment()
if not configuration["key_configured"]:
    print("Gemini is not configured. Restore your existing GEMINI_API_KEY in", configuration["env_file"])
    print("Credentials are not distributed in project ZIPs. Local mathematical tools still work without Gemini.")
CONFIG
.venv/bin/python -m scripts.seed
(cd frontend && npm ci)
echo "Setup complete. Run: bash start.command"
echo "Use Sandbox / Test without credentials. Instructions: START_HERE.md"
