# Third-party technologies and AI assistance
The original CognixRoute project and synthetic sample documents were created with OpenAI Codex assistance. Participant must disclose this assistance and understand the code before presenting it. No model training or fine-tuning occurred.

| Dependency/provider | Purpose | License / terms |
|---|---|---|
| React / React DOM | UI | MIT |
| Vite / TypeScript | build / types | MIT / Apache-2.0 |
| Lucide React | icons | ISC |
| React Flow (@xyflow/react) | execution graph | MIT |
| Recharts | telemetry charts | MIT |
| TanStack Query | server state | MIT |
| FastAPI / Pydantic | API and schemas | MIT |
| Uvicorn | ASGI server | BSD-3-Clause |
| HTTPX | async provider HTTP | BSD-3-Clause |
| pypdf | PDF extraction | BSD-3-Clause |
| python-multipart / python-dotenv | uploads / environment | Apache-2.0 / BSD-3-Clause |
| pytest / pytest-asyncio / Vitest / Testing Library | tests | MIT |
| SQLite / Python standard library | persistence and safe tools | public domain / PSF |
| Google Gemini API | live model inference, vision, speech | Google API terms; requires participant account |
| DM Sans / Space Grotesk via Google Fonts | optional typography | SIL Open Font License; system font fallback |

Dependency licenses must remain with distributed packages. Check installed package metadata for exact notices. `frontend/package-lock.json` pins resolved frontend versions. Backend requirements pin tested direct versions. Model identifiers are configured by the participant; no proprietary model weights are bundled. No third-party training dataset is used; evaluation samples are original synthetic smoke cases. No affiliation or sponsorship is claimed.

Repair additions: SymPy (BSD), scikit-learn (BSD), python-docx (MIT), Mutagen (GPL), RapidOCR (Apache-2.0), optional PyMuPDF/MuPDF (AGPL/commercial). Review their distribution obligations before redistribution or public deployment. No provider weights were fine-tuned. Local OCR uses pretrained text-recognition weights distributed with RapidOCR.
