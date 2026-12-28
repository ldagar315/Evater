// Regenerates both sitemaps from the page set already in them, with lastmod
// taken from the last commit that touched the file each page is rendered from,
// so the date cannot drift from the content. One shape for every entry: loc and
// lastmod only.
//
// Usage: node scripts/generate-sitemaps.mjs [--dry]
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync, readdirSync } from 'node:fs'
import { resolve, dirname } from 'node:path'

const dry = process.argv.includes('--dry')
const root = resolve(new URL('..', import.meta.url).pathname)
const repo = resolve(root, '..')
const site = 'https://evater.xyz'
const sources = ['public/sitemap-pages.xml', 'public/sitemap.xml']

function gitDate(file) {
  try {
    const out = execFileSync('git', ['log', '-1', '--format=%cs', 'origin/main', '--', file], { cwd: repo, encoding: 'utf8' }).trim()
    return out || null
  } catch {
    return null
  }
}

// The URL set comes from the file itself, so nothing is invented here.
const urls = []
for (const file of sources) {
  const text = readFileSync(resolve(root, file), 'utf8')
  for (const match of text.matchAll(/<loc>([^<]+)<\/loc>/g)) {
    if (!urls.includes(match[1])) urls.push(match[1])
  }
}

// Publication dates for daily papers come from the module, not the file's commit
// date, because that file is regenerated every day.
const dailyDates = new Map()
const dailyModule = readFileSync(resolve(root, 'src/data/dailyPapers.ts'), 'utf8')
for (const match of dailyModule.matchAll(/"slug":\s*"([^"]+)"[\s\S]{0,400}?"date":\s*"([^"]+)"/g)) {
  dailyDates.set(match[1], match[2])
}

// One pass over the content files, so each slug knows which files mention it.
const contentFiles = []
function collect(dir, depth = 0) {
  const abs = resolve(root, dir)
  let entries = []
  try {
    entries = readdirSync(abs, { withFileTypes: true })
  } catch {
    return
  }
  for (const entry of entries) {
    if (entry.isFile() && /\.(ts|tsx|md)$/.test(entry.name)) contentFiles.push(`frontend/${dir}/${entry.name}`)
    else if (entry.isDirectory() && depth < 2) collect(`${dir}/${entry.name}`, depth + 1)
  }
}
// Guide bodies live in subdirectories too (src/data/scienceFurtherGuides,
// src/data/mathsGuides); missing them dated a guide from its metadata file.
for (const dir of ['src/data', 'src/pages', 'src/components']) collect(dir)
const contents = new Map(contentFiles.map((file) => [file, readFileSync(resolve(repo, file), 'utf8')]))

const staticPages = {
  '/': ['frontend/src/pages/LandingPage.tsx'],
  '/about': ['frontend/src/pages/AboutPage.tsx'],
  '/papers': ['frontend/src/pages/PapersPage.tsx', 'frontend/src/data/paperCollections.ts'],
  '/papers/daily': ['frontend/src/pages/DailyPapersIndexPage.tsx'],
  '/blog': ['frontend/src/pages/BlogPage.tsx'],
}

const dateCache = new Map()
function lastCommitDate(files) {
  let newest = null
  for (const file of files) {
    if (!dateCache.has(file)) dateCache.set(file, gitDate(file))
    const date = dateCache.get(file)
    if (date && (!newest || date > newest)) newest = date
  }
  return newest
}

const results = []
const unresolved = []
for (const url of urls) {
  const path = url.replace(site, '').replace(/\/$/, '') || '/'

  if (path.startsWith('/papers/daily/')) {
    const slug = path.split('/').pop()
    const date = dailyDates.get(slug)
    if (date) results.push([url, date])
    else unresolved.push(url)
    continue
  }
  if (staticPages[path]) {
    const date = lastCommitDate(staticPages[path])
    date ? results.push([url, date]) : unresolved.push(url)
    continue
  }
  const slug = path.split('/').pop()
  // Files that only reference a slug must not date the page it renders.
  const referrers = new Set([
    'frontend/src/data/dailyPaperGuides.ts',
    'frontend/src/data/dailyPapers.ts',
    'frontend/src/data/blogPracticeTargets.ts',
    'frontend/src/data/reviewedPracticeTargets.ts',
    'frontend/src/data/paperDetails.ts',
    'frontend/src/data/paperSamples.ts',
  ])
  const mentioning = contentFiles.filter(
    (file) => !referrers.has(file) && !file.startsWith('frontend/src/pages/') && contents.get(file).includes(slug),
  )
  if (path.startsWith('/papers/')) {
    for (const extra of ['frontend/src/data/paperDetails.ts', 'frontend/src/data/paperSamples.ts']) {
      if (!mentioning.includes(extra)) mentioning.push(extra)
    }
  }
  // A guide's body is often a markdown file that never repeats its own slug.
  // Any markdown imported by the file that defines the entry is part of the page.
  const extraSources = []
  for (const file of mentioning) {
    const text = contents.get(file) || ''
    for (const candidate of contentFiles) {
      if (!candidate.endsWith('.md')) continue
      const base = candidate.split('/').pop().replace(/\.md$/, '')
      if (base.length > 4 && text.includes(base)) extraSources.push(candidate)
    }
  }
  const date = lastCommitDate([...(mentioning.length ? mentioning : ['frontend/src/App.tsx']), ...extraSources])
  date ? results.push([url, date]) : unresolved.push(url)
}

results.sort((a, b) => (a[0] < b[0] ? -1 : 1))
const xml = `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${results
  .map(([url, date]) => `  <url><loc>${url}</loc><lastmod>${date}</lastmod></url>`)
  .join('\n')}\n</urlset>\n`

if (!dry) {
  for (const file of sources) writeFileSync(resolve(root, file), xml)
}
console.log(`entries: ${results.length}, unresolved: ${unresolved.length}`)
if (unresolved.length) console.log('unresolved:', unresolved.slice(0, 5).join(' '))
const changed = results.filter(([url, date]) => !readFileSync(resolve(root, sources[0]), 'utf8').includes(`<loc>${url}</loc><lastmod>${date}</lastmod>`))
console.log(`entries whose date changed: ${changed.length}`)
console.log(changed.slice(0, 6).map(([url, date]) => `${date} ${url}`).join('\n'))
