#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ] || [ ! -d frontend/node_modules ]; then
  echo "Run bash setup.command first."
  exit 1
fi
exec .venv/bin/python -m scripts.dev
