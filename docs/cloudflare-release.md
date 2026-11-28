# Evater on Cloudflare Pages

## Build

- Root: `frontend`
- Build command: `npm run build:cloudflare`
- Output: `dist`
- Node version: 22
- Keep prerendering enabled. Chromium installs before Vite builds.
- Do not copy Netlify's `/opt/build/cache/puppeteer` setting to Pages. Let Puppeteer use its own default cache.
- Production Supabase configuration is pinned in `src/lib/supabaseConfig.ts`. API defaults stay on the existing Modal host. Never upload private server credentials to the frontend environment.

The post-build script adapts only the output. It removes Netlify's unsupported custom404 rewrite. Pages serves `dist/404.html` natively, while23explicit app routes retain200proxies. No wildcardSPA fallback. It adds noindex headers on Pages hostnames, not on the future customdomain. Netlify sources stay unchanged for rollback.

## Branches and builds

1. Small PRs target `integration`, created from verified main.
2. Freeze a tested batch as `release/<batch-name>`.
3. Pages production branch: `main`. Keep automatic production deployments off until migration testing is complete.
4. Preview deployments: Custom, include `release/*` only. No blanket exclude, since exclusions win.
5. Review exactreleasecommit, frontendtests/typecheckdelta, fullprerenderbuild, deployedroute/status/header/assetchecks and realpixels.
6. Once existing approvalgates pass, releaseonebatchPRto main. Bringreleasedstatebackto integration.

Do not merge held PRs merely to fill a batch. Backendchangeson main can stilltriggerModal independently. Budgetonecandidatebuildandoneproductionbuildpernormalbatch;retriesareextra. Pathfiltersaresecondary,not a substitute forbranchcontrols.

## Before live cutover

- Record deployedcommit and candidateURL.
- Verify homepage, papershub, bothsubjectcollections, representativepaperHTML/PDF, bloglesson, staticassets, authscreen, deeplink200, unknownblog404, unknownroot404, canonicaltags, sitemapandrobots.
- Verify authorizedtestaccountlogin/logout/sessionrefresh andproductionAPI/CORS. Previeworiginmayneedexplicitbackend/Supabaseredirectapproval;do not expandCORSwithawildcard.
- Inventory currentDNS includingmail/authrecords,TTL,nameservers,NetlifydomainandTLSsettings. Preserveexactrollbackrecords.
- Obtain approval for exactDNS/nameserverchange and productionactivation. No domainattachment,nameserverchange or paidplan is authorized by this file.
- KeepNetlify intact through verifiedcutover and rollbackwindow. DNSrollbackisnotinstant.

Official references: https://developers.cloudflare.com/pages/configuration/redirects/ , https://developers.cloudflare.com/pages/configuration/headers/ , https://developers.cloudflare.com/pages/configuration/branch-build-controls/ .
