import { mkdir, readFile, writeFile, copyFile } from 'node:fs/promises';

// Netlify accepts custom 404 rewrites; Pages uses a top-level 404.html instead.
// Keep Netlify's source intact so rollback does not need a repository change.
const source = await readFile(new URL('../public/_redirects', import.meta.url), 'utf8');
const rules = source.split('\n').filter(line => line.trim() && !line.trim().startsWith('#'));
const valid = rules.filter(line => !/^\/\*\s+\/404\.html\s+404$/.test(line.trim())).map(line => line.replace(' /index.html 200', ' /app-shell 200'));
if (valid.some(line => !/\s(200|301)$/.test(line.trim()))) {
  throw new Error('Unexpected rule: review Pages support before deploying');
}
await readFile(new URL('../dist/404.html', import.meta.url));
await mkdir(new URL('../dist', import.meta.url), { recursive: true });
await copyFile(new URL('../dist/index.html', import.meta.url), new URL('../dist/app-shell.html', import.meta.url));
await writeFile(new URL('../dist/_redirects', import.meta.url), '# Pages app routes; unknown paths use the native 404.html\n' + valid.join('\n') + '\n');
await writeFile(new URL('../dist/_headers', import.meta.url), '# Keep both production and preview Pages hostnames out of search indexes.\nhttps://:project.pages.dev/*\n  X-Robots-Tag: noindex\nhttps://:version.:project.pages.dev/*\n  X-Robots-Tag: noindex\n');
console.log(`Prepared ${valid.length} Pages app-route proxies, native404 and pages.dev noindex headers`);
