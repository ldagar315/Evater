# Evater on Cloudflare Pages

## Verified staging, 28 November 2026

- Production project: `evater-production`, Direct Upload, static assets only.
- Candidate: https://evater-production.pages.dev/
- Immutable deployment: https://d85ebae9.evater-production.pages.dev/
- Deployment ID: `d85ebae9-07cc-4d5b-8f9d-aacae5902e5e`.
- Artifact SHA256: `11eab83156138ab9073f65e3cb07ad6c55b0afecd7bfce27beb7644fd8297dc0`.
- Artifact source: main `eb5d56fff6a4e82ee54e71648808a6327e3ce4da` plus the adapter in this PR. The dashboard's `main` label is not proof that the PR was merged.
- No custom domain attached. No IONOS delegation or backend change made.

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

## Two approval-gated checkpoints

### 1. DNS delegation, website remains Netlify

The pending Cloudflare Free zone has 13 records reconciled against the full IONOS inventory: exact host, type, content, priority and TTL. All records are DNS only. Apex and www TTLs are 300 seconds; other records are 3600 seconds. Preserve the original zone backup privately.

Assigned Cloudflare nameservers:

- `heidi.ns.cloudflare.com`
- `pablo.ns.cloudflare.com`

Existing IONOS nameservers:

- `ns1122.ui-dns.biz`
- `ns1041.ui-dns.de`
- `ns1050.ui-dns.org`
- `ns1057.ui-dns.com`

Only after explicit approval, recheck the inventory and public DS state, then replace the four registrar nameservers with the two assigned nameservers. Keep apex A `75.2.60.5` and www CNAME `jolly-daffodil-5426d3.netlify.app` during this checkpoint. Verify authoritative DNS, all mail records and the existing Netlify website. Stop if the zone is not Active or anything differs. Nameserver propagation is not instant.

### 2. Live hosting activation

Cloudflare currently requires the DNS zone to be Active before adding the apex Pages custom domain, so custom-domain TLS cannot be fully staged before checkpoint 1.

Only within explicit hosting activation approval, attach apex and www to `evater-production`, review the exact proposed DNS changes, and replace only the web records with the Pages target `evater-production.pages.dev`. Preserve the canonical www-to-apex redirect and all nonweb records. Review redirect behavior before saving. Verify HTTPS/TLS, public pages and PDFs, canonical/noindex behavior, app deeplinks, email/password auth, Google OAuth and production API practice flows immediately. Do not declare completion until these checks pass.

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
