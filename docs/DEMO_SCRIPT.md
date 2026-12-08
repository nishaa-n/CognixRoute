# Demo script (≤ 5 minutes)

Before recording: `bash start.command`; upload `sample_company_policy.txt`; Live mode; Auto profile. Run steps 2 and 6 once beforehand to confirm quota. Only show what works on your machine.

| Time | Screen | Action | Narration |
|---|---|---|---|
| 0:00–0:25 | Overview | Show metrics, component health | "CognixRoute designs a computational graph for every request instead of sending everything to one model. Metrics here come from real traces; failures are excluded from latency." |
| 0:25–0:55 | Studio | "What is the capital of Japan?" | "A simple fact goes to the lightest model, one call. Tokens and an estimated list-price cost are measured from the provider's usage report." |
| 0:55–1:25 | Studio | Compound interest example, then "Convert 5 km to m" | "Deterministic work never touches an LLM: parse, compute, verify independently, answer. ₹23,466.40, zero model calls, deterministically verified." |
| 1:25–2:00 | Studio | "According to the company policy, what is the probation period?" then "…CEO's name?" | "Retrieval with exact page and section citations. When the evidence is absent, it says so instead of inventing." |
| 2:00–2:35 | Studio | Document + calculator example | "Retriever, evidence extraction, calculator and source verification cooperate: ₹18,500 × 37 = ₹6,84,500, with the cited sentence." |
| 2:35–3:05 | Studio, Accuracy | Complex reasoning example | "A complex request gets a stronger model and a verifier on a different model, because advanced and verifier share one quota." |
| 3:05–3:35 | Sandbox | Fault "Invalid tool arguments" + Calculate 12*13 | "This is a labelled simulated failure. The engine classifies it and changes the pathway: structured extraction feeds the same calculator, then re-verifies." |
| 3:35–4:05 | Benchmark Arena | Show your live smoke result (or run smoke live) | "Paired comparison against a fixed single-model pipeline with identical evidence; latency is compared only on cases both answered correctly. Report the numbers you actually measured." |
| 4:05–4:35 | Adaptive Learning | Classifier card, policy state | "We trained our own intent classifier: 78 % on unseen template families, model alone. The routing policy fits only from graded executions and activates only if validation beats the heuristic." |
| 4:35–5:00 | Overview | Close | "Right-sized computation, transparent graphs, verification where it matters, and honest measurement." |

If the live benchmark has not been run, say so explicitly and show the offline result: 39/39 tool, document and CSV cases correct with zero model calls.
