# CognixRoute branding and registry layout

Cognitive Intelligence and Execution. Self-Optimizing Adaptive AI Inference Architecture.

Visible application branding, navigation monogram, logo/favicon, browser title/description, package metadata, README/documentation, generated report filenames/text, development launcher messages and FastAPI documentation metadata now use CognixRoute. Existing single-user access-token controls are preserved; the project does not have separate login/registration pages, and none were invented. The installed directory remains `/Users/nisha/Downloads/NeuroRoute` so existing launch commands and configuration paths keep working. Database/environment/storage identifiers and historical training/evaluation records remain unchanged.

Model Registry uses equal370px flex-column cards (360px on mobile). The icon/status/name header and action footer do not shrink; the keyboard-focusable details region owns vertical scrolling with min-height:0, contained overscroll and thin theme-matched scrollbars. Long identifiers, pricing and errors wrap. Global application header/footer styles are explicitly reset inside cards. The registry configuration notice wraps on mobile as well. No model information or controls were removed.

Measured browser checks: all9 cards equal height and width at1440px,768px and390px;390px document width matches viewport. Scrolling Verifier from0 to275.5px leaves card/header/footer coordinates unchanged. Calculator connection testing still updates genuine functional-test results. Frontend24 tests, lint and production build passed; backend218 tests passed. Existing production chunk-size warning remains advisory. Raw measurements: `results/cognixroute-ui-validation.json`.

The frontend updates through Vite. A backend restart loads the updated API documentation title; backend intelligence and credentials were not modified.
