// Regenerates both sitemaps with lastmod taken from the last commit that
// touched a file which actually renders the page.
//
// Three rules, each of them learned from a wrong date:
// 1. Only files that render the page count. A test file never does.
// 2. A markdown body attaches through the import that binds it to its entry,
//    never by matching its basename inside another module's text.
// 3. Daily papers are dated from their published row, because the module that
//    holds them is regenerated every day.
//
// Usage: node scripts/generate-sitemaps.mjs [--dry]
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync, readdirSync } from 'node:fs'
import { resolve } from 'node:path'

const dry = process.argv.includes('--dry')
const root = resolve(new URL('..', import.meta.url).pathname)
const repo = resolve(root, '..')
const site = 'https://evater.xyz'
// One file carries the URL set. sitemap.xml is an index that points at it, so
// the two paths never hold the same list twice, and a sitemap reader that
// follows the index sees exactly the same pages.
const pagesFile = 'public/sitemap-pages.xml'
const indexFile = 'public/sitemap.xml'

const isTest = (file) => /\.test\.(ts|tsx)$/.test(file)

function gitDate(file) {
  try {
    const out = execFileSync('git', ['log', '-1', '--format=%cs', 'origin/main', '--', file], { cwd: repo, encoding: 'utf8' }).trim()
    return out || null
  } catch {
    return null
  }
}


// Daily paper dates come from the published row, not from the module's commit.
const dailyDates = new Map()
const dailyModule = readFileSync(resolve(root, 'src/data/dailyPapers.ts'), 'utf8')
for (const match of dailyModule.matchAll(/"slug":\s*"([^"]+)"[\s\S]{0,400}?"date":\s*"([^"]+)"/g)) dailyDates.set(match[1], match[2])

// Content files: everything under src/data, tests excluded. Pages and
// components are only sources where a static route names them explicitly.
const dataFiles = []
function collect(dir) {
  let entries = []
  try {
    entries = readdirSync(resolve(root, dir), { withFileTypes: true })
  } catch {
    return
  }
  for (const entry of entries) {
    const path = `${dir}/${entry.name}`
    if (entry.isFile() && /\.(ts|tsx|md)$/.test(entry.name) && !isTest(path)) dataFiles.push(`frontend/${path}`)
    else if (entry.isDirectory()) collect(path)
  }
}
collect('src/data')

const contents = new Map(dataFiles.map((file) => [file, readFileSync(resolve(repo, file), 'utf8')]))

// A static route is rendered by the component that owns it.
const staticPages = {
  '/': ['frontend/src/pages/LandingPage.tsx'],
  '/about': ['frontend/src/pages/AboutPage.tsx'],
  '/papers': ['frontend/src/pages/PapersPage.tsx'],
  '/papers/daily': ['frontend/src/pages/DailyPapersIndexPage.tsx'],
  '/blog': ['frontend/src/pages/BlogPage.tsx'],
}

const dateCache = new Map()
function newestCommit(files) {
  let newest = null
  for (const file of files) {
    if (!dateCache.has(file)) dateCache.set(file, gitDate(file))
    const date = dateCache.get(file)
    if (date && (!newest || date > newest)) newest = date
  }
  return newest
}

// Follow entry -> content variable -> import path, inside the defining file.
function importedBody(file, slug) {
  const text = contents.get(file) || ''
  const at = text.search(new RegExp(`slug['"]?\\s*:\\s*['"]${slug}['"]`))
  if (at === -1) return null
  const entry = text.slice(at, at + 6000)
  const contentVar = entry.match(/content:\s*([A-Za-z0-9_]+)/)
  if (!contentVar) return null
  const importRe = new RegExp(`import\\s+${contentVar[1]}\\s+from\\s+'([^']+)'`)
  const imp = text.match(importRe)
  if (!imp) return null
  const rel = imp[1].replace(/\?raw$/, '')
  const dir = file.replace(/^frontend\//, '').split('/').slice(0, -1).join('/')
  const parts = `${dir}/${rel}`.split('/')
  const out = []
  for (const part of parts) {
    if (part === '..') out.pop()
    else if (part !== '.') out.push(part)
  }
  return `frontend/${out.join('/')}`
}

// The URL set is discovered from what defines the pages. The sitemap this
// script writes is output, so it can never be its own input: reading it back
// meant a new page could not enter the file unless someone typed its URL in.
const discovered = new Map()
function add(path, why) {
  const url = `${site}${path}`
  if (!discovered.has(url)) discovered.set(url, why)
}

for (const path of Object.keys(staticPages)) add(path === '/' ? '/' : `${path}/`, 'static route')

const collectionsSource = readFileSync(resolve(root, 'src/data/paperCollections.ts'), 'utf8')
for (const match of collectionsSource.matchAll(/path:\s*'([^']+)'/g)) add(match[1], 'paper collection')

const detailsSource = readFileSync(resolve(root, 'src/data/paperDetails.ts'), 'utf8')
// Each detail page is built by detail(paperId, slug, ...), so the slug is an
// argument rather than a property.
for (const match of detailsSource.matchAll(/detail\(\s*'[^']+',\s*'([^']+)'/g)) add(`/papers/${match[1]}/`, 'paper detail')

for (const slug of dailyDates.keys()) add(`/papers/daily/${slug}/`, 'daily paper row')

// Every guide module writes its entries with a slug; each one is a blog page.
const guideModules = [
  'blogPosts',
  'mathsChapterGuides',
  'scienceChapterGuides',
  'scienceFurtherGuides',
  'class6Guides',
  'class7Guides',
  'class9Guides',
  'class10Guides',
  'resourceGuides',
]
for (const module of guideModules) {
  let text = ''
  try {
    text = readFileSync(resolve(root, `src/data/${module}.ts`), 'utf8')
  } catch {
    continue
  }
  for (const match of text.matchAll(/slug['"]?\s*:\s*['"]([^'"]+)['"]/g)) add(`/blog/${match[1]}/`, module)
}

// Some slugs are aliases that the host redirects (301) to the canonical page.
// A sitemap lists the canonical URL, so an alias path is not a page of its own.
// This reads public/_redirects so that adding a redirect there also keeps the
// alias out of the sitemap, instead of quietly putting a 301 in it.
const redirectSources = new Set()
try {
  for (const line of readFileSync(resolve(root, 'public/_redirects'), 'utf8').split('\n')) {
    const parts = line.trim().split(/\s+/)
    if (parts.length >= 3 && parts[0].startsWith('/') && parts[2] === '301') redirectSources.add(parts[0].replace(/\/$/, ''))
  }
} catch {
  // no redirects file: nothing to exclude
}
const aliasUrls = [...discovered.keys()].filter((url) => redirectSources.has(url.replace(site, '').replace(/\/$/, '')))
for (const url of aliasUrls) discovered.delete(url)

const urls = [...discovered.keys()]

// Standing check: the sitemap and the prerender list both describe the same
// public pages, so a disagreement is a page a reader can reach and a crawler
// cannot, or the other way round. This only reports; it never edits a route.
let prerenderRoutes = []
try {
  const config = readFileSync(resolve(root, 'vite.config.ts'), 'utf8')
  const list = (config.match(/const PRERENDER_ROUTES[\s\S]*?= \[([\s\S]*?)\n\];/) || [])[1] || ''
  prerenderRoutes = [...list.matchAll(/'([^']+)'/g)].map((match) => match[1])
} catch {
  // no config to compare against
}
const prerenderSet = new Set(prerenderRoutes.map((route) => (route === '/' ? '/' : `${route.replace(/\/$/, '')}/`)))
const sitemapSet = new Set(urls.map((url) => url.replace(site, '')))
const prerenderedOnly = [...prerenderSet].filter((route) => !sitemapSet.has(route))
const sitemapOnly = [...sitemapSet].filter((route) => !prerenderSet.has(route))
const previousUrls = new Set(
  [...readFileSync(resolve(root, pagesFile), 'utf8').matchAll(/<loc>([^<]+)<\/loc>/g)].map((match) => match[1]),
)
const addedUrls = urls.filter((url) => !previousUrls.has(url))
const removedUrls = [...previousUrls].filter((url) => !urls.includes(url))
console.log(`discovered: ${urls.length}, in file before this run: ${previousUrls.size}`)
console.log('new to the file:', addedUrls.join('\n') || 'none')
console.log('no longer discovered:', removedUrls.join('\n') || 'none')
console.log('alias paths left out:', aliasUrls.join('\n') || 'none')
console.log(`prerender routes: ${prerenderSet.size}, sitemap: ${sitemapSet.size}`)
console.log('prerendered but not in the sitemap:', prerenderedOnly.join('\n') || 'none')
console.log('in the sitemap but not prerendered:', sitemapOnly.join('\n') || 'none')

const results = []
const unresolved = []
const used = new Map()
for (const url of urls) {
  const path = url.replace(site, '').replace(/\/$/, '') || '/'

  if (path.startsWith('/papers/daily/')) {
    const date = dailyDates.get(path.split('/').pop())
    if (date) { results.push([url, date]); used.set(url, 'daily-row'); } else unresolved.push(url)
    continue
  }
  if (staticPages[path]) {
    // The daily index lists every paper, so a new paper dates it even when its
    // own component has not changed. Take the later of the two.
    const componentDate = newestCommit(staticPages[path])
    const dailyNewest = path === '/papers/daily' ? [...dailyDates.values()].sort().pop() : null
    const date = dailyNewest && (!componentDate || dailyNewest > componentDate) ? dailyNewest : componentDate
    if (date) { results.push([url, date]); used.set(url, staticPages[path][0]) } else unresolved.push(url)
    continue
  }
  if (path.startsWith('/papers/')) {
    const files = ['frontend/src/data/paperDetails.ts', 'frontend/src/data/paperSamples.ts']
    const date = newestCommit(files)
    if (date) { results.push([url, date]); used.set(url, 'paper-details') } else unresolved.push(url)
    continue
  }
  const slug = path.split('/').pop()
  // Entries are written both as "slug": "..." and as slug: '...'.
  const slugPattern = new RegExp(`slug['"]?\\s*:\\s*['"]${slug}['"]`)
  const definers = dataFiles.filter((file) => slugPattern.test(contents.get(file)))
  const files = [...definers]
  for (const definer of definers) {
    const body = importedBody(definer, slug)
    if (body) files.push(body)
  }
  const date = newestCommit(files)
  if (date) { results.push([url, date]); used.set(url, files.join(' ')) } else unresolved.push(url)
}

results.sort((a, b) => (a[0] < b[0] ? -1 : 1))

const previous = new Map()
for (const match of readFileSync(resolve(root, pagesFile), 'utf8').matchAll(/<loc>([^<]+)<\/loc><lastmod>([^<]+)<\/lastmod>/g)) previous.set(match[1], match[2])
const older = results.filter(([url, date]) => previous.get(url) && previous.get(url) > date)
const newer = results.filter(([url, date]) => previous.get(url) && previous.get(url) < date)
const same = results.filter(([url, date]) => previous.get(url) === date)

const xml = `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${results
  .map(([url, date]) => `  <url><loc>${url}</loc><lastmod>${date}</lastmod></url>`)
  .join('\n')}\n</urlset>\n`

// The index names the one child sitemap and carries the newest date in it.
const newestDate = results.reduce((newest, [, date]) => (!newest || date > newest ? date : newest), null)
const indexXml = `<?xml version="1.0" encoding="UTF-8"?>\n<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n  <sitemap><loc>${site}/sitemap-pages.xml</loc>${newestDate ? `<lastmod>${newestDate}</lastmod>` : ''}</sitemap>\n</sitemapindex>\n`

if (!dry) {
  writeFileSync(resolve(root, pagesFile), xml)
  writeFileSync(resolve(root, indexFile), indexXml)
}

console.log(`entries: ${results.length}, unresolved: ${unresolved.length}`)
console.log(`unchanged: ${same.length}, moved earlier: ${older.length}, moved later: ${newer.length}`)
console.log('moved later (should be none):', newer.slice(0, 8).map(([u, d]) => `${d} ${u}`).join('\n') || 'none')
console.log('unresolved:', unresolved.join('\n'))
console.log('moved earlier, sample:', older.slice(0, 8).map(([u, d]) => `${previous.get(u)} -> ${d} ${u}`).join('\n') || 'none')
