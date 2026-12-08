# CognixRoute API connection recovery — 6 December 2026

The API and frontend services were no longer listening on127.0.0.1:8000/5173. The backend log showed a clean shutdown, not an application traceback. Separately, the installed project .env contained an empty GEMINI_API_KEY. No evidence establishes which external action emptied it.

Restored only the empty key from the existing original project copy, without logging credentials or overwriting nonempty settings. File permissions are owner-only. Started the existing start.command launcher; no database, auth identifier, model configuration or trained artifact was replaced.

Actual verification: backend and frontend-proxied health endpoints both HTTP200; provider status key_configured=true/env_exists=true; CognixRoute OpenAPI metadata loaded; real factual inference returned Tokyo;17×23 completed as391 with0 model calls and1 tool call. Browser Model Registry shows configured credential and no connection alert. Gemini Medium role passed a real functional check; local role availability remains independent of cloud health. Advanced validation is separately tracked and never inferred healthy from the API transport alone.

Run later if stopped: cd "/Users/nisha/Downloads/NeuroRoute" then bash start.command. Keep the launching session running. The existing path intentionally remains stable. A configured API key does not guarantee unlimited provider quota.

Final actual availability:8/9. Advanced primary gemini-3.6-flash timed out; previously working gemini-3.8-flash was confirmed in the current API model list and restored into the empty Advanced fallback setting. Its actual functional call received provider HTTP503, so the component remains honestly unavailable. Existing recovery/cooldown monitoring remains responsible for later retry; no reset time is invented. Other settings and existing nonempty credentials were preserved. No source change was required to restore stopped services.
