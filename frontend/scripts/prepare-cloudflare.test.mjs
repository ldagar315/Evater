import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile, mkdtemp, mkdir, writeFile, cp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { execFileSync } from 'node:child_process';

test('Pages output retains explicit app routes, native404 and preview noindex', async () => {
  const root = await mkdtemp(join(tmpdir(), 'evater-pages-'));
  try {
    await mkdir(join(root, 'scripts'));
    await mkdir(join(root, 'public'));
    await mkdir(join(root, 'dist'));
    await cp(new URL('./prepare-cloudflare.mjs', import.meta.url), join(root, 'scripts/prepare-cloudflare.mjs'));
    const original = await readFile(new URL('../public/_redirects', import.meta.url), 'utf8');
    await writeFile(join(root, 'public/_redirects'), original);
    await writeFile(join(root, 'dist/index.html'), '<html>app shell</html>');
    await writeFile(join(root, 'dist/404.html'), 'notfound');
    execFileSync(process.execPath, [join(root, 'scripts/prepare-cloudflare.mjs')]);
    const output = await readFile(join(root, 'dist/_redirects'), 'utf8');
    assert(!output.split('\n').some(line => line.startsWith('/* ')));
    const originalRoutes = original.split('\n').filter(line => line.endsWith(' 200'));
    assert.deepEqual(output.split('\n').filter(line => line.endsWith(' 200')), originalRoutes.map(line => line.replace(' /index.html 200', ' /app-shell 200')));
    assert.equal(await readFile(join(root, 'dist/app-shell.html'), 'utf8'), '<html>app shell</html>');
    assert.equal(await readFile(join(root, 'public/_redirects'), 'utf8'), original);
    const headers = await readFile(join(root, 'dist/_headers'), 'utf8');
    assert(headers.includes('https://:project.pages.dev/*'));
    assert(headers.includes('https://:version.:project.pages.dev/*'));
    assert(!headers.includes('evater.xyz'));
    assert.equal(await readFile(join(root, 'dist/404.html'), 'utf8'), 'notfound');
  } finally { await rm(root, { recursive: true, force: true }); }
});
