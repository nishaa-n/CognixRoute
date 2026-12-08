# Known limitations (honest status)

**Not validated in this build environment (no API key available here):** live Gemini generation with the new key, model discovery, real 429 behaviour, vision and audio processing, live verifier behaviour, live benchmark comparison, live route-policy fitting, live confidence calibration. The provider code paths are exercised with an HTTP mock transport (labelled fault injection) and in sandbox.

- **Live routing policy: NOT FITTED.** Requires graded LLM-route observations from the user's key.
- **Confidence is uncalibrated** in live mode (0 graded live samples). Scores are labelled by kind; not probabilities.
- **Pricing:** `gemini-3.1-flash-lite` from the official Gemini Developer API page; `gemini-3.5-flash-lite` and `gemini-3.6-flash` use **Vertex AI list prices** because the retrievable Developer API page copy (last updated 2026-06-02) did not list them. Verify and override with `MODEL_PRICING_JSON`. Free-tier usage is free of charge; CognixRoute cannot detect your billing tier, so costs are *estimated list price*.
- **Quota limits** are not discoverable through the Gemini API; set `GEMINI_RATE_LIMITS_JSON` from your AI Studio dashboard for client-side RPM/RPD enforcement. Without it, CognixRoute reacts to 429s.
- Advanced and verifier share `gemini-3.6-flash`: the verifier automatically uses a different available model (cross-model check, usually a lighter one), which is more independent but less capable; when no other model is available, same-model verification is labelled less independent.
- Intent classifier trained on synthetic templates; post-fix hybrid accuracy is optimistic (see TRAINING_AND_EVALUATION.md).
- Retrieval: hashed vectors + BM25, no neural embedding model; no OCR for scanned PDFs.
- Vision chart values come from the model and are not independently verified; only the arithmetic on them is.
- No audio sample is bundled (no offline TTS here); `scripts/make_sample_audio.sh` creates it on macOS. MP3 duration is not computed.
- Currency conversion intentionally unsupported (no timestamped rate source).
- Single-user local app; no per-user isolation. Set `NEUROROUTE_ACCESS_TOKEN` before any exposure.
- Cancellation stops further operations; an in-flight provider request may still complete and be billed.
- LLM classification fallback (low classifier confidence) applies only to language intents.
- Docker files from v0.2 were not re-tested.
