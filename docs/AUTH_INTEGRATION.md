# CognixRoute authentication integration — 6 December 2026

Integrated only the supplied authentication modules and authentication-specific changes to shared files. The Codex project remains authoritative. A pre-change source checkpoint and consistent SQLite backups were created before integration in the Codex workspace `backups/cognix-auth-20261206-185643` directory (private permissions). The original `CognixRoute_Auth_Transfer` package remains intact for reference; its shared-file patches were merged selectively.

## Implemented

- Original Antigravity login/showcase layout and scoped navy styles. The corrected heading is native `Welcome Back` text: transparent background, no background image and no image-based text. Checked in the running browser.
- Email/password registration and login using the package's salted PBKDF2 hashing and SQLite users; Google authorization-code OAuth using existing server-side credentials, signed browser-bound state and S256 PKCE.
- Persistent, opaque HttpOnly `cr_session` cookie, SameSite=Lax, Secure over HTTPS. Only token hashes are stored in SQLite. No session token is returned in login JSON or persisted in JavaScript/localStorage. Valid sessions restore through `/api/auth/me` when reopening. Logout revokes the server session and removes the cookie; expired workspace requests return to sign-in.
- Server-side protection for workspace APIs, plus origin checks and authentication throttling. The existing secret `X-API-Key` service-client path remains compatible; it is not an anonymous browser login bypass. API health and authentication entry points remain public. The transfer's unauthenticated client-only demo bypass was not enabled: private workspace access requires a real session.
- Owner-scoped traces, files, retrieval, attachments, settings, provider mode, benchmarks, custom datasets, activity history and learning observations/checkpoints. Background inference/benchmark tasks retain their request owner. Client caches and active streams are cleared when accounts change or users sign out.
- Secure Google linking: an existing password account must first sign in with its password before linking Google. This avoids linking an attacker-controlled pre-registration by matching email alone. A linked Google subject cannot be silently replaced.

## Data and configuration preservation

The latest Codex workspace database was copied consistently with SQLite's backup API into `CognixRoute/data/neuroroute.db`. Existing accounts and account-owned conversations from the auth source were merged additively; no Antigravity inference/UI/backend implementation replaced Codex features.

Transferred five existing authentication accounts and four account-owned traces. Per the user's explicit owner instruction, 241 legacy local executions, five files, two activity events and 31 observations were assigned to that existing account. Existing benchmark history and custom datasets were preserved and namespaced. Existing trained policy configurations and training checkpoints were retained under the owner's workspace. Additional anonymous data in the auth source remains preserved in its original database/backup, rather than being exposed to arbitrary accounts.

Existing inference environment values were compared with the original installation: all preserved. Only missing Google OAuth values were securely merged from the auth source; no credential values are included here. `.env.example` documents `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET`, optional `GOOGLE_OAUTH_REDIRECT_URI` and optional `AUTH_SESSION_SECRET`. No new dependencies were necessary. Local frontend dependencies were reused; no versions were changed. The generated OAuth state secret persists in SQLite if no environment secret is supplied.

Migrations add auth tables and owner columns/indexes without deleting existing rows. `scripts/integrate_auth_data.py` performs the one-time additive private-data transfer; it refuses to repeat ownership reassignment after its completion marker. Do not run it against another account's database without a backup and explicit legacy-owner selection.

## Validation

- 290 backend tests passed, including registration/login, real local cookie sessions, expiry, restoration, logout/revocation, protected routes, origin rejection, Google state/PKCE, account linking, per-user documents/history/benchmarks/learning and all existing inference/benchmark/provider regressions. External Google responses are intercepted only in isolated automated tests; production uses Google's real endpoints.
- 30 frontend tests passed; lint, TypeScript checking through production build, and build passed. Existing bundle-size advisory remains.
- Real Chrome Google login completed using the existing OAuth client and the requested existing account. Browser refresh retained the session and restored the previous workspace. Logout returned to Welcome Back; real Google re-login restored the same account and history.
- Real authenticated inference: `Calculate 47 * 23.` returned 1,081, deterministically verified, zero model calls and one tool call (33ms in the observed run). The result persisted and appeared after signing out and back in.
- Running registry retained 9/9 operational logical components; all five existing knowledge files were visible. Benchmark Arena restored its existing live paired results and exports. Benchmark execution paths also pass the automated regression suite; no new live benchmark score is claimed from this auth-only change.
- Hash comparison with the pre-auth checkpoint confirmed the provider engines, routing algorithms, classifier, mathematics implementation, component health implementation, Route Intelligence, main workspace stylesheet and Dataset Manager were unchanged. Execution, storage and learning shared files changed only for authentication ownership/isolation and context propagation.

Standalone browser specs were updated for cookie authentication and the corrected heading. They create explicitly named test accounts; run them against a dedicated test database, not a user's personal database. Live Google verification above used the attached normal browser rather than fabricating an identity or editing session cookies.

## Remaining external limitations

Google's existing OAuth consent screen still shows its registered client name, `NeuroRoute`; CognixRoute's own login/application branding is corrected. That external name belongs to the existing Google Auth Platform configuration and was not modified. Password recovery honestly reports that outbound email is not configured; no reset email or token is fabricated. No changes to API billing or credentials were made.

## Run

```sh
cd "/Users/nisha/Downloads/CognixRoute"
bash start.command
```

Open http://127.0.0.1:5173. Google redirect used and verified: `http://127.0.0.1:5173/api/auth/google/callback`. Preserve the existing private `.env` and `data` directory when moving the project; release ZIPs exclude credentials, user databases and sessions.

Google OAuth reference: https://developers.google.com/identity/protocols/oauth2/web-server .
