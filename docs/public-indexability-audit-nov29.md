# Public HTML discovery audit, 29 November 2026

Scope: integration 5149556, local production prerender output. This does not
measure Google indexing, ranking, live HTTP headers or sitemap fetch status.

Before: all 86 sitemap URLs had nonempty static HTML and matching canonicals,
with no detected noindex. 74 were reachable from home through HTML anchors.
Twelve older blog pages were not reachable; eight had no inbound anchor from
another sitemap page. Paper detail links were already reachable and unchanged.

Cause in the blog directory: only nine cards render per page. Pagination uses
state buttons, not crawlable URL links. JSON-LD lists are not HTML anchor links.

Change: a visible complete published-guide index below the existing directory.
Search, cards and interactive pagination are unchanged. The held Story of
Numbers guide is excluded from the catalog, sitemap and prerender routes in
this SEO-only candidate. Its source file is preserved for separate review.
Fresh production build: all 85 URLs are reachable and match the current live
sitemap set exactly. The blog hub has 50 article anchors. The held guide is
absent from sitemap, built blog index and rendered route output.

Verification:
- Full production prerender build passed, before and after change.
- All 85 canonical/static/noindex/body/heading/graph checks pass after change.
- 10 Python audit/hosting tests pass, including negative fixtures.
- 551 frontend tests across 100 files pass.
- Typecheck is NOT clean. Its output is identical with the original BlogPage
  restored: existing unused React imports, legacy question types and other
  type debt. No new diagnostics from this change.
- Fresh isolated 320/390/1280 screenshots checked; 50 anchors and no overflow.
- An actual index anchor was clicked and navigated to its guide at all sizes.

Run: python scripts/audit_public_indexability.py --output /tmp/indexability.json
Run after a full frontend build, never after PRERENDER=false.

Live sitemap has 85 URLs. Integration has one additional held guide:
https://evater.xyz/blog/ncert-class-8-maths-story-of-numbers-study-guide/
Do not confuse this difference with an unexplained live indexing failure.

No production settings, DNS, database, merges or deployment changes made.
