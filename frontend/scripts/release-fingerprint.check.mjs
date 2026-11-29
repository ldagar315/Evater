import { test } from 'node:test'
import assert from 'node:assert/strict'
import { fingerprint, verifyOrigin } from './release-fingerprint.mjs'
const html = '<html><script type="module" src="/assets/app.js"></script></html>'
const candidate = fingerprint(html, new Map([['/assets/app.js', Buffer.from('candidate')]]))
test('matching candidate passes without claiming binding readiness', () => assert.equal(verifyOrigin(candidate, candidate, { server: 'cloudflare' }), true))
test('HTTP200 from Netlify behind Cloudflare is rejected', () => assert.throws(() => verifyOrigin(candidate, candidate, { server: 'cloudflare', 'x-nf-request-id': 'fixture' }), /Netlify/))
test('Netlify server and cache headers are rejected', () => { for (const h of [{server:'Netlify'},{'cache-status':'Netlify Edge'}]) assert.throws(() => verifyOrigin(candidate,candidate,h), /Netlify/) })
test('different script bytes are rejected despite same filename and HTTP200', () => assert.throws(() => verifyOrigin(candidate, fingerprint(html, new Map([['/assets/app.js',Buffer.from('old-origin')]]))), /do not match/))
test('different HTML is rejected', () => assert.throws(() => verifyOrigin(candidate, fingerprint(html+'old',new Map([['/assets/app.js',Buffer.from('candidate')]]))), /do not match/))
test('missing asset and missing scripts fail closed', () => { assert.throws(() => fingerprint(html,new Map()),/Missing/);assert.throws(() => fingerprint('<html>error</html>',new Map()),/No script/) })
