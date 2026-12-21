# Evater on Cloudflare Pages

## Current safe state, 29 November 2026

DNS delegation completed, but the hosting migration did not. The first apex activation produced HTTP 522 at approximately 00:36 IST and was rolled back by 00:37 IST. All 13 DNS records were restored to the original host/type/content/priority/TTL values, DNS only. Public HTTPS was checked again at 07:23 IST: apex 200 from Netlify; www 301 to apex from Netlify.

The Cloudflare zone is Active with heidi/pablo nameservers. Apex remains A 75.2.60.5, www remains CNAME jolly-daffodil-5426d3.netlify.app, both TTL 300. Eleven nonweb records remain unchanged. The Pages apex association was pending HTTP validation after rollback; www was never activated. This is a timestamped observation, not current binding proof for a later attempt.

NO automatic retry. Do not cycle DNS to test guesses. The project owner decides the next step. The original approval does not authorize a new maintenance window, paid workaround, support message or backend change. Keep Netlify intact.

### Why the safe state is a hold

Pages HTTP validation needs its challenge path reachable. Restoring Netlify may prevent the pending binding from completing. Waiting alone is not a proven remedy. Free Origin Rules cannot override the DNS origin, Host header or SNI; those overrides are Enterprise-only. The Pages API response includes TXT fields but no documented create/edit parameter selects TXT prevalidation for this existing HTTP binding. Cloudflare for SaaS prevalidation is a different product, not a Pages workaround.

Free private support excludes technical cases. The public Pages Community category is available, but a post needs approval and a usable Community login. No post has been made. If no supported safe route is found, another attempt requires an explicit maintenance-risk decision, acceptable outage budget and abort/rollback deadline. No validation-duration guarantee exists here.

A direct request to a Cloudflare edge IP returned 200 after rollback, but its HTML/assets and headers showed Netlify, not Pages. Never count that as a Pages pass. Require both an active binding/certificate and a matching candidate fingerprint before claiming the custom domain serves Pages.

## Verified staging, 28 November 2026

- Production project: `evater-production`, Direct Upload, static assets only.
- Candidate: https://evater-production.pages.dev/
- Immutable deployment: https://d85ebae9.evater-production.pages.dev/
- Deployment ID: `d85ebae9-07cc-4d5b-8f9d-aacae5902e5e`.
- Artifact SHA256: `11eab83156138ab9073f65e3cb07ad6c55b0afecd7bfce27beb7644fd8297dc0`.
- Artifact source: main `eb5d56fff6a4e82ee54e71648808a6327e3ce4da` plus the adapter in this PR. The dashboard's `main` label is not proof that the PR was merged.
- This staging snapshot preceded the failed activation. Current state is recorded above; no backend change was made.

## Git-connected builds, 21 December 2026

`evater-production` is now connected to `ldagar315/Evater` instead of taking dashboard uploads. Settings, matching the Build section below: production branch `main`, root directory `frontend`, build command `npm run build:cloudflare`, output `dist`. A push to `main` builds and deploys; there is no separate upload step.

Why the connection replaced uploads: on 21 December a dashboard upload of a locally built archive was deployed and every app route started 308-redirecting to `/`. The archive was built with plain `vite build`, so its `_redirects` pointed the app routes at `/index.html` and it carried no `app-shell.html` or `_headers`. Pages canonicalises those `/index.html` proxies by redirecting the app path to `/`, which is the failure this document already warned about. Production was rolled back to deployment `96178d29` within minutes and served normally.

The rule that follows: a Pages artifact must come from `npm run build:cloudflare`, never from `vite build` alone. If an artifact is ever uploaded by hand again, check that `app-shell.html` and `_headers` exist inside it before deploying, and that `_redirects` targets `/app-shell`, not `/index.html`.

## Build

Root `frontend`, Node 22. Run `npm ci`, then `npm run build:cloudflare`; output `dist`. Keep prerendering enabled. The command installs Chromium before Vite builds. Do not copy Netlify's Puppeteer cache path.

The output adapter keeps Netlify sources intact, copies the application shell to `app-shell.html`, rewrites the 23 explicit app routes to extensionless `/app-shell`, uses native `404.html`, and applies noindex only to Pages hostnames. Using `/index.html` as a proxy causes Pages canonicalization to redirect app paths to `/`.

Production Supabase configuration is pinned in the client source. Modal API defaults stay unchanged. Never put private server credentials in frontend environment variables.

## Batch releases

1. Small PRs target `integration`. Existing holds remain in force.
2. Freeze an exact tested batch as `release/<batch-name>`.
3. Run frontend tests, typecheck delta review, full prerender build, and adapter tests. Review the exact artifact and commit.
4. Upload one candidate artifact to Pages and check routes, headers, assets, PDFs and desktop/mobile pixels. Do not upload each small PR.
5. Merge the approved batch to main only under the existing merge authority. Record the artifact hash and source commit for every release. Bring released changes back to integration.
6. Upload the approved artifact explicitly. Direct Upload has no automatic Git builds, so small PRs do not consume Cloudflare build jobs.

Direct Upload is a supported permanent route. It cannot be converted to Git integration in place; a future Git-integrated setup requires a new project. Cloudflare's Git setup currently lists Evater but fails to retrieve branches. The official app remains scoped to Evater only. Do not keep repeating authorization.

GitHub Actions plus Wrangler is a supported future automation option, using explicit release dispatch and a Pages Edit API token stored as a repository secret. It is not configured and is not required for this migration. Do not add credentials or an automatic deploy trigger without review.

## Checks completed and limits

Public pages, subject collections, blog, sitemap, robots, PDF and app deeplinks pass on the permanent Pages project. Unknown root and blog paths return real 404. Pages hostnames return noindex; canonical URLs remain evater.xyz. Desktop pixels pass. The identical artifact on the temporary migration project passed 390px mobile layout, QA email/password login, session persistence across a new browser, logout and protected-route rejection.

The backend currently allows exactly the production origins `https://evater.xyz` and `https://www.evater.xyz`. Both return matching Access-Control-Allow-Origin headers. Pages preview origins do not, so full preview API practice flows cannot pass without a backend change. Do not expand CORS for this migration. Moving the frontend while retaining its production origins does not itself require CORS changes.

Real-domain Cloudflare TLS, Google OAuth and complete practice/create/submit flows remain untested until authorized activation. A preview pass does not prove these pass.

## Future activation gate

The earlier two-phase procedure was attempted. DNS delegation succeeded; hosting activation failed and was rolled back. Do not rerun that procedure on its prior approval.

Before another attempt: read current DNS/binding/certificate state, verify Netlify rollback, resolve a supported validation path or explicitly approved downtime risk, then obtain the applicable decision. Preserve all nonweb records. Verify real artifact origin, HTTP/TLS, 404, app routes, canonical/noindex, PDFs, auth, OAuth and practice after any approved switch. A preview pass is not custom-domain readiness.

## Rollback without reversing nameservers

Keep Netlify's site, apex/www custom domains and TLS certificate intact throughout the rollback window. Recheck them immediately before activation.

If hosting activation fails:

1. Remove the Pages apex/www domain association if needed to release automatically managed records.
2. Restore Cloudflare apex A `75.2.60.5`, DNS only, TTL 300.
3. Restore Cloudflare www CNAME `jolly-daffodil-5426d3.netlify.app`, DNS only, TTL 300.
4. Leave Cloudflare delegation and all 11 nonweb records unchanged.
5. Verify apex/www HTTPS and the prior Netlify public/auth/API behavior.

Recursive caches and TTLs mean rollback is not instant. Nameserver reversal is a last resort for systemic DNS failure, not the primary website rollback.

## Stop conditions

Stop before the affected commit if there is any record mismatch, unexpected DS/DNSSEC state, zone not Active, mail mismatch, custom-domain or TLS error, unexpected target/proxy behavior, new charge, credential or permission scope, or any unresolved approval gap. Stop and use approved rollback if production routes, assets, canonical/noindex, auth, OAuth or practice flows fail after activation. Do not reset credentials, change Supabase, expand CORS, deploy backend changes or merge held PRs as a workaround.

## Official references

- https://developers.cloudflare.com/pages/get-started/direct-upload/
- https://developers.cloudflare.com/pages/how-to/use-direct-upload-with-continuous-integration/
- https://developers.cloudflare.com/pages/configuration/git-integration/troubleshooting/
- https://developers.cloudflare.com/pages/configuration/custom-domains/
- https://developers.cloudflare.com/pages/configuration/redirects/
- https://developers.cloudflare.com/pages/configuration/headers/

## Diagnosis references

- https://developers.cloudflare.com/pages/configuration/debugging-pages/
- https://developers.cloudflare.com/rules/origin-rules/
- https://developers.cloudflare.com/api/resources/pages/subresources/projects/subresources/domains/methods/create/
- https://developers.cloudflare.com/api/resources/pages/subresources/projects/subresources/domains/methods/edit/
- https://developers.cloudflare.com/support/troubleshooting/general-troubleshooting/contacting-cloudflare-support/

## Offline batch rehearsal, 29 November

Local rehearsal combines the exact PR210 adapter with PR211 type cleanup and PR212 intercepted reliability harness. This is NOT a released commit, main merge or uploaded deployment. The rehearsed artifact SHA256 is ca7b803187a86a9a63a4cbf6dabc80cafe238f0d8ecf2547c099572d827f1aaa. It must be regenerated and rechecked if the selected source changes.

- 551 unit tests / 100 files pass, full Chrome prerender passes.
- 24/24 intercepted practice browser scenarios pass at 320/390/1280.
- Typecheck remains failing: 33 diagnostics / 50 lines, reduced from 54 / 71 by PR211.
- 7 Node adapter/fingerprint checks pass. Node check files use .check.mjs so Vitest does not collect them as empty suites. Run node --test scripts/*.check.mjs separately.
- Fingerprint manifest hashes root HTML and each module script. The check command rejects Netlify response markers and any HTML/script-byte difference. HTTP200 alone is never enough.

```
node scripts/release-fingerprint.mjs create dist candidate-fingerprint.json
node scripts/release-fingerprint.mjs check https://APPROVED-CANDIDATE-HOST/ candidate-fingerprint.json
```

A fingerprint pass says only that those bytes match and obvious Netlify markers are absent. Independently verify the Pages binding and certificate are active, DNS is intended, app/CORS/auth paths work, and actual rendered pixels are correct. Do not run another cutover from this rehearsal.
