import importlib.util
from pathlib import Path
import tempfile
import unittest
spec = importlib.util.spec_from_file_location('audit', Path(__file__).resolve().parents[1] / 'scripts/audit_public_indexability.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

class PublicIndexability(unittest.TestCase):
    def fixture(self, root, child_link=True, noindex=False, canonical=True):
        (root / 'sitemap.xml').write_text('<urlset><url><loc>https://evater.xyz/</loc></url><url><loc>https://evater.xyz/blog/older/</loc></url></urlset>')
        for path, url in [('', 'https://evater.xyz/'), ('blog/older', 'https://evater.xyz/blog/older/')]:
            d = root / path; d.mkdir(parents=True, exist_ok=True)
            c = f'<link rel="canonical" href="{url}">' if canonical else ''
            r = '<meta name="robots" content="noindex, follow">' if noindex else ''
            link = '<a href="/blog/older/">Older guide</a>' if not path and child_link else ''
            (d / 'index.html').write_text(f'<html><head>{c}{r}</head><body><h1>Useful guide</h1>{link}<p>{"Useful teaching. " * 25}</p></body></html>')
    def test_all_reachable(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); self.fixture(root)
            self.assertEqual(audit.audit(root)['failed'],0)
    def test_button_only_pagination_does_not_create_crawlable_links(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); self.fixture(root, child_link=False)
            page=audit.audit(root)['pages'][1]
            self.assertIn('not_reachable_from_home',page['issues'])
            self.assertIn('no_crawlable_inbound_link',page['issues'])
    def test_noindex_and_missing_canonical_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); self.fixture(root,noindex=True,canonical=False)
            page=audit.audit(root)['pages'][0]
            self.assertIn('noindex',page['issues'])
            self.assertIn('canonical_missing_duplicate_or_mismatch',page['issues'])
    def test_missing_static_page_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); self.fixture(root)
            (root/'blog/older/index.html').unlink()
            self.assertIn('missing_static_html',audit.audit(root)['pages'][1]['issues'])
