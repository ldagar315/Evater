// Loopback-only visual QA: Class 10 balancing item as a `matching` question in the real practice page.
// Mocks Supabase/auth/API with fixtures. No network, no production request. Usage: node qa-class10-matching.mjs <outdir>
import { build } from 'esbuild'
import puppeteer from 'puppeteer'
import { createServer } from 'node:http'
import { mkdtemp, mkdir, readFile, writeFile, rm } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { execFileSync } from 'node:child_process'
const cwd = process.cwd(), out = resolve(process.argv[2] || '/tmp/qa-matching'); await mkdir(out, { recursive: true })
const temp = await mkdtemp(join(cwd, '.qa-match-'))
const FX = JSON.parse(await readFile(process.env.QA_FIXTURE || new URL('./qa/fixtures/class10-matching.json', import.meta.url), 'utf8'))
const questions = FX.questions
await writeFile(join(temp, 'sb.ts'), `export const supabase={auth:{getSession:async()=>({data:{session:{access_token:'fixture',user:{id:'fixture-user'}}}}),onAuthStateChange:()=>({data:{subscription:{unsubscribe(){}}}})},from:()=>({select:async()=>({data:[],error:null})})};`)
await writeFile(join(temp, 'app.ts'), `export const useAppState=()=>({setLatestPracticeResult:()=>{}, setLastGeneratedTest:()=>{}});`)
await writeFile(join(temp, 'header.tsx'), `export const Header=()=>null;`)
await writeFile(join(temp, 'auth.ts'), `export const useAuthContext=()=>({user:{id:'fixture-user'}});export const supabaseConfigured=true;`)
const code = await build({ stdin: { contents: `import React from'react';import{createRoot}from'react-dom/client';import{MemoryRouter}from'react-router-dom';import{QuestionBankPracticePage}from'./src/pages/QuestionBankPracticePage';createRoot(document.getElementById('root')).render(<MemoryRouter initialEntries={['/practice?subject=science&chapterNumber=1&grade=10']}><QuestionBankPracticePage/></MemoryRouter>);`, resolveDir: cwd, loader: 'tsx' }, bundle: true, write: false, format: 'esm', jsx: 'automatic', define: { 'process.env.NODE_ENV': '"production"', 'import.meta.env': '{"DEV":false,"PROD":true}' }, plugins: [{ name: 'fx', setup(b) { b.onResolve({ filter: /contexts\/AppStateContext$/ }, () => ({ path: join(temp, 'app.ts') })); b.onResolve({ filter: /(^|\/)supabase$/ }, () => ({ path: join(temp, 'sb.ts') })); b.onResolve({ filter: /components\/layout\/Header$/ }, () => ({ path: join(temp, 'header.tsx') })); b.onResolve({ filter: /contexts\/AuthContext$/ }, () => ({ path: join(temp, 'auth.ts') })) } }] })
await writeFile(join(temp, 'bundle.js'), code.outputFiles[0].text)
execFileSync(resolve(cwd, 'node_modules/.bin/tailwindcss'), ['-i', 'src/index.css', '-o', join(temp, 'style.css'), '--minify'], { cwd, stdio: 'pipe' })
await writeFile(join(temp, 'style.css'), (await readFile(join(temp, 'style.css'), 'utf8')).replace(/@import\s+url\([^)]*\);/g, ''))
const server = createServer(async (req, res) => { const p = req.url.split('?')[0]; if (p === '/bundle.js' || p === '/style.css') { res.setHeader('Content-Type', p.endsWith('js') ? 'application/javascript' : 'text/css'); res.end(await readFile(join(temp, p.slice(1)))); return } res.setHeader('Content-Type', 'text/html'); res.end('<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="stylesheet" href="/style.css"><div id="root"></div><script type="module" src="/bundle.js"></script>') })
await new Promise(r => server.listen(0, '127.0.0.1', r)); const origin = `http://127.0.0.1:${server.address().port}`
const browser = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: true, args: ['--no-sandbox', '--disable-dev-shm-usage'] })
const seen = [], errs = []
try {
  for (const [scenario, width] of [['mixed', 320], ['mixed', 390], ['mixed', 1280], ['mixed', 768], ['none', 390]]) {
    const page = await browser.newPage(); await page.setViewport({ width, height: 844, deviceScaleFactor: 2 }); await page.setRequestInterception(true)
    page.on('pageerror', e => errs.push(e.message))
    page.on('request', r => {
      const u = r.url()
      if (u.startsWith(origin)) return r.continue()
      seen.push(r.method() + ' ' + u.replace(/\?.*/, ''))
      const json = o => r.respond({ status: 200, contentType: 'application/json', headers: { 'access-control-allow-origin': '*' }, body: JSON.stringify(o) })
      if (r.method() === 'OPTIONS') return r.respond({ status: 204, headers: { 'access-control-allow-origin': '*', 'access-control-allow-headers': '*', 'access-control-allow-methods': '*' } })
      if (u.includes('/api/v1/chapters')) return json({ chapters: [{ id: 'ch-fixture', sequence_number: 1, title: 'Chemical Reactions and Equations' }] })
      if (u.includes('/submit')) return json({ test_id: 't1', block_number: 1, block_score: FX.scen[scenario].results.reduce((a, x) => a + x.marks_awarded, 0), block_total: FX.scen[scenario].results.reduce((a, x) => a + x.maximum_marks, 0), percentage: Math.round(10000 * FX.scen[scenario].results.reduce((a, x) => a + x.marks_awarded, 0) / FX.scen[scenario].results.reduce((a, x) => a + x.maximum_marks, 0)) / 100, results: FX.scen[scenario].results, mastery_updates: [], next_block: null, completed: true })
      if (u.includes('/api/v1/tests')) return json({ test_id: 't1', block_number: 1, block_size: 2, question_count: 2, questions, routing: { difficulty: 'easy', focus_concept_ids: [], status: 'on_track' } })
      r.abort()
    })
    await page.goto(origin, { waitUntil: 'networkidle0' })
    await new Promise(r=>setTimeout(r,1500)); console.log('PAGE', (await page.evaluate(()=>document.body.innerText)).slice(0,500).replace(/\n/g,' | '), errs.join(';'), [...new Set(seen)].join(','))
    const btn = await page.waitForFunction(() => [...document.querySelectorAll('button')].find(b => /^Start /.test(b.textContent.trim()) && !b.disabled), { timeout: 8000 })
    await btn.asElement().click()
    await page.waitForSelector('select', { timeout: 8000 })
    await page.screenshot({ path: join(out, `matching-${width}-empty.png`), fullPage: true })
    const tag = `${scenario}-${width}`
    page.on('dialog', d => d.accept())
    const choose = async (answers) => { const sel = await page.$$('select'); const ids = Object.keys(answers); for (let i = 0; i < ids.length; i++) await sel[i].select(String(answers[ids[i]])) }
    const ans = FX.scen[scenario].answers
    if (width === 768) {
      const first = (await page.$$('select'))[0]; await first.focus()
      await page.keyboard.press('ArrowDown'); await page.keyboard.press('Tab'); await page.keyboard.press('ArrowDown'); await page.keyboard.press('ArrowDown')
      const kb = await page.evaluate(() => ({ active: document.activeElement?.tagName, values: [...document.querySelectorAll('select')].map(e => e.value) }))
      console.log('KEYBOARD', JSON.stringify(kb))
    }
    if (scenario === 'mixed') {
      await choose(ans.q1)
      await page.screenshot({ path: join(out, `q1-filled-${tag}.png`), fullPage: true })
      await page.evaluate(() => [...document.querySelectorAll('button')].find(b => /Next question/.test(b.textContent)).click())
      await page.waitForFunction(() => /Question 2/.test(document.body.innerText))
      await choose(ans.q2)
      await page.evaluate(() => [...document.querySelectorAll('button')].find(b => /Back/.test(b.textContent)).click())
      await page.waitForFunction(() => /Question 1\n/.test(document.body.innerText) || /Question 1/.test(document.body.innerText))
      const kept = await page.$$eval('select', els => els.map(e => e.value))
      console.log(tag, 'retained after Back:', JSON.stringify(kept), 'expected', JSON.stringify(Object.values(ans.q1)))
      await page.evaluate(() => [...document.querySelectorAll('button')].find(b => /Next question/.test(b.textContent)).click())
      await page.waitForFunction(() => /Question 2/.test(document.body.innerText))
      const kept2 = await page.$$eval('select', els => els.map(e => e.value))
      console.log(tag, 'retained Q2 after return:', JSON.stringify(kept2), 'expected', JSON.stringify(Object.values(ans.q2)))
    } else {
      await page.evaluate(() => [...document.querySelectorAll('button')].find(b => /Next question/.test(b.textContent)).click())
      await page.waitForFunction(() => /Question 2/.test(document.body.innerText))
    }
    await page.evaluate(() => [...document.querySelectorAll('button')].find(b => /Finish test/.test(b.textContent)).click())
    await page.waitForFunction(() => /Correct|Review this one/.test(document.body.innerText), { timeout: 8000 })
    await page.screenshot({ path: join(out, `result-${tag}.png`), fullPage: true })
    console.log(tag, 'RESULT TEXT', (await page.evaluate(() => document.body.innerText)).replace(/\n+/g, ' | ').slice(0, 1400))
    const m = await page.evaluate(() => ({ selects: document.querySelectorAll('select').length, overflowX: document.documentElement.scrollWidth > innerWidth, text: document.body.innerText.slice(0, 700), attribution: /Siyavula/.test(document.body.innerText), subscripts: /CuCO₃/.test(document.body.innerText) }))
    console.log(width, JSON.stringify(m)); await page.close()
  }
  console.log('requests', JSON.stringify([...new Set(seen)]), 'errors', JSON.stringify(errs))
} finally { await browser.close(); server.close(); await rm(temp, { recursive: true, force: true }) }
