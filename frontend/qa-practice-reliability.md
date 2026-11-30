# Practice reliability regression matrix

Run the real built application/router/Supabase SDK locally with intercepted synthetic responses only. No request reaches the real backend, no actual account or attempt is created, and no production result is claimed.

```
PUPPETEER_EXECUTABLE_PATH=/usr/bin/google-chrome npm run build
QA_EVIDENCE=/tmp/evater-practice-evidence node qa-practice-reliability.mjs
```

Nov 29 baseline eb5d56f: 24/24 scenarios passed at 320, 390 and 1280px. Scenarios: start success, chapter-load failure/retry, start failure/retry, submit failure/retry, submit unauthorized/retry, delayed start, delayed scoring, revoked session at bootstrap. No horizontal overflow, unexpected remote requests or browser exceptions. Submit failures preserve the question and selected answer; successful retry sends the same answer. Delayed scoring disables Finish and shows the blocking overlay. Revoked bootstrap returns to authentication.

The unauthorized fixture returns success on the next synthetic response to check answer preservation only. It does NOT prove real session refresh works or that retrying an expired session succeeds on production. Auth expiry during an already open test remains a separate live-validation limitation.

No application defect reproduced in this bounded matrix, so no product behavior was changed. The test harness is the deliverable, not a speedup or a live end-to-end certification. Case-study, multi-block adaptation, full ten-minute timeout and browser interruption recovery are not covered by this matrix.
