"""Audit rendered public HTML without claiming Google's indexing state.

Run after the full production prerender build. JSON is one record per canonical
URL, with explicit failures, inbound links and root reachability.
"""
import argparse
from collections import deque
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import urljoin, urlparse
import xml.etree.ElementTree as ET

ORIGIN = 'https://evater.xyz'

def canonical_path(url):
    path = urlparse(url).path
    return path.rstrip('/') or '/'

class Document(HTMLParser):
    def __init__(self):
        super().__init__()
        self.canonicals = []
        self.robots = []
        self.links = []
        self.headings = []
        self.text = []
        self.ignored = 0
        self.heading = False
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ('script', 'style'): self.ignored += 1
        if tag == 'link' and 'canonical' in a.get('rel', '').split(): self.canonicals.append(a.get('href', ''))
        if tag == 'meta' and a.get('name', '').lower() in ('robots', 'googlebot'): self.robots.append(a.get('content', '').lower())
        if tag == 'a' and a.get('href'): self.links.append(a['href'])
        if tag == 'h1': self.heading = True
    def handle_endtag(self, tag):
        if tag in ('script', 'style'): self.ignored = max(0, self.ignored - 1)
        if tag == 'h1': self.heading = False
    def handle_data(self, data):
        if not self.ignored:
            self.text.append(data)
            if self.heading: self.headings.append(data)

def audit(dist):
    urls = [e.text for e in ET.parse(dist / 'sitemap.xml').getroot().findall('{*}url/{*}loc')]
    if len(urls) != len(set(urls)): raise ValueError('Duplicate sitemap URLs')
    paths = {canonical_path(url): url for url in urls}
    if len(paths) != len(urls): raise ValueError('Duplicate canonical paths')
    records, graph = [], {}
    for url in urls:
        path = canonical_path(url)
        html = dist / path.lstrip('/') / 'index.html'
        issues = []
        doc = Document()
        if not html.is_file(): issues.append('missing_static_html')
        else: doc.feed(html.read_text())
        if doc.canonicals != [url]: issues.append('canonical_missing_duplicate_or_mismatch')
        if any('noindex' in value or 'none' in value.split(',') for value in doc.robots): issues.append('noindex')
        if not ''.join(doc.headings).strip(): issues.append('missing_h1')
        visible = ' '.join(' '.join(doc.text).split())
        if len(visible) < 150: issues.append('sparse_or_empty_html')
        links = set()
        for href in doc.links:
            absolute = urljoin(url, href)
            if urlparse(absolute).netloc == urlparse(ORIGIN).netloc:
                target = canonical_path(absolute)
                if target in paths and target != path: links.add(target)
        graph[path] = links
        records.append({'url': url, 'static_html': html.is_file(), 'canonical': doc.canonicals, 'issues': issues, 'visible_characters': len(visible), 'internal_targets': sorted(links)})
    reached, queue = {'/'}, deque(['/'])
    while queue:
        for target in graph.get(queue.popleft(), set()):
            if target not in reached: reached.add(target); queue.append(target)
    for row in records:
        path = canonical_path(row['url'])
        row['inbound_pages'] = sum(path in targets for targets in graph.values())
        row['reachable_from_home'] = path in reached
        if path != '/' and not row['inbound_pages']: row['issues'].append('no_crawlable_inbound_link')
        if path not in reached: row['issues'].append('not_reachable_from_home')
        row['google_index_status'] = 'not_checked_by_this_offline_audit'
    return {'scope': 'local rendered HTML, not Google indexing or production HTTP', 'total_urls': len(records), 'passed': sum(not r['issues'] for r in records), 'failed': sum(bool(r['issues']) for r in records), 'pages': records}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dist', type=Path, default=Path('frontend/dist'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit(args.dist)
    output = json.dumps(result, indent=2)
    if args.output: args.output.write_text(output + '\n')
    else: print(output)
    raise SystemExit(bool(result['failed']))
