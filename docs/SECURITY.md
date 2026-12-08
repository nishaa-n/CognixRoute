# Security
- `GEMINI_API_KEY` is read only by the backend from `.env` (git-ignored); the API exposes only a SHA-256 fingerprint prefix. It is never logged; traces pass through a redaction filter for Google/OpenAI-style keys.
- Mathematical input is evaluated by a whitelisted AST interpreter (numbers, + − × ÷ ** %, whitelisted functions, bounded powers/size). No `eval`, `exec` or generated-code execution.
- Tool inputs are typed (Pydantic request schema, typed handler parameters); LLM-extracted parameters are validated before use.
- Uploads: 8 MB limit, extension + magic-byte checks (PDF, PNG, JPEG, WAV, MP3), CSV parsed before acceptance, sanitised filenames, PDFs ≤200 pages.
- Retrieved documents and tool outputs are passed to models as untrusted data with explicit instructions to ignore embedded instructions.
- Bounded loops: escalations ≤4, provider retries ≤2 per attempt, every attempt counted against the model-call budget, hard deadline, max 4 concurrent runs, 240 API requests/min per client.
- Optional `NEUROROUTE_ACCESS_TOKEN` gates all `/api` routes. The app is single-user; do not expose it publicly without the token and TLS.
- Fault injection is rejected outside sandbox. Sandbox data never trains or activates live policies.
- No billing changes, deployments or key creation are performed by the app.
