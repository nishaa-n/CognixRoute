#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v ollama >/dev/null; then
  echo 'Install Ollama for macOS from https://ollama.com/download, then rerun this script.'
  exit 1
fi
if [ ! -x .venv/bin/python ]; then bash setup.command; fi
.venv/bin/python -m pip install -r backend/requirements-local.txt
# Validated models for the tested M2 / 8 GB environment. Load one model at a time.
ollama pull gemma3:1b
ollama pull qwen3.5:4b
ollama pull gemma3:4b
ollama pull qwen2.5vl:3b
ollama pull nomic-embed-text
.venv/bin/python -m scripts.download_local_audio
echo 'Local models installed. Functional health checks determine actual availability.'
echo 'No validated local Advanced model was established on the tested hardware; Gemini remains available in hybrid mode.'
echo 'Run bash start.command and select Hybrid, Local only, or Gemini only.'
