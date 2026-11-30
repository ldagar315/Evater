import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

export function fingerprint(html, bodies) {
  const scripts = [...html.matchAll(/<script\b[^>]*\bsrc=["']([^"']+)["']/g)].map(m => m[1]).sort()
  if (!scripts.length) throw new Error('No script assets found; cannot identify candidate')
  const hashes = scripts.map(path => {
    const body = bodies.get(path)
    if (!body) throw new Error(`Missing script body: ${path}`)
    return { path, sha256: createHash('sha256').update(body).digest('hex') }
  })
  return { html_sha256: createHash('sha256').update(html).digest('hex'), scripts: hashes }
}

export function verifyOrigin(expected, actual, headers = {}) {
  if (String(headers.server || '').toLowerCase().includes('netlify') || headers['x-nf-request-id'] || String(headers['cache-status'] || '').includes('Netlify')) throw new Error('Netlify origin detected; this is not Pages validation')
  if (JSON.stringify(expected) !== JSON.stringify(actual)) throw new Error('Candidate HTML/assets do not match')
  return true
}

if (process.argv[1]?.endsWith('release-fingerprint.mjs')) {
  const [mode, rootOrUrl, manifest] = process.argv.slice(2)
  if (!['create', 'check'].includes(mode) || !rootOrUrl || !manifest) throw new Error('Usage: create DIST MANIFEST | check HTTPS_URL MANIFEST')
  const bodies = new Map()
  if (mode === 'create') {
    const html = await readFile(join(rootOrUrl, 'index.html'), 'utf8')
    for (const match of html.matchAll(/<script\b[^>]*\bsrc=["']([^"']+)["']/g)) bodies.set(match[1], await readFile(join(rootOrUrl, match[1])))
    await writeFile(manifest, JSON.stringify(fingerprint(html, bodies), null, 2) + '\n')
    console.log('Candidate fingerprint written')
  } else {
    const base = new URL(rootOrUrl)
    if (base.protocol !== 'https:') throw new Error('HTTPS required')
    const response = await fetch(base, { redirect: 'error', signal: AbortSignal.timeout(15000) })
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    const html = await response.text()
    for (const match of html.matchAll(/<script\b[^>]*\bsrc=["']([^"']+)["']/g)) {
      const asset = new URL(match[1], base)
      if (asset.origin !== base.origin) throw new Error('Cross-origin script requires manual review')
      const r = await fetch(asset, { redirect: 'error', signal: AbortSignal.timeout(15000) })
      if (!r.ok) throw new Error(`Asset HTTP ${r.status}`)
      bodies.set(match[1], Buffer.from(await r.arrayBuffer()))
    }
    verifyOrigin(JSON.parse(await readFile(manifest, 'utf8')), fingerprint(html, bodies), Object.fromEntries(response.headers))
    console.log('Candidate HTML/scripts match. This alone does not prove hostname/certificate binding readiness or full application behavior.')
  }
}
