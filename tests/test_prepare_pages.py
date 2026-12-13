import importlib.util
from pathlib import Path
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location(
    "stage_site", Path(__file__).resolve().parents[1] / "scripts" / "prepare-pages.py"
)
stage_site = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage_site)
SITE_URL = "https://alexanderthclark.github.io/pols4728/"


class StageSiteTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "docs"
        self.source.mkdir()
        self.output = self.root / "published"

    def page(self, path, body="", head=""):
        target = self.source / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"<!doctype html><html><head>{head}</head><body>{body}</body></html>", encoding="utf-8")
        return target

    def stage(self):
        return stage_site.stage_site(self.source, self.output, SITE_URL)

    def test_only_exact_direct_links_are_allowed_and_sources_are_unchanged(self):
        self.page("index.html", '<a href="./lesson/">Lesson</a>')
        self.page("lesson/index.html", '<a href="reading.html">Notes</a>')
        self.page("lesson/reading.html")
        self.page("lesson/nested/index.html")
        self.page("unlisted/index.html")
        (self.source / "asset.bin").write_bytes(b"\x00\xff")
        before = {p.relative_to(self.source): p.read_bytes() for p in self.source.rglob("*") if p.is_file()}
        allowed, count = self.stage()
        self.assertEqual(allowed, {Path("index.html"), Path("lesson/index.html")})
        self.assertEqual(count, 3)
        for relative, original in before.items():
            self.assertEqual((self.source / relative).read_bytes(), original)
            published = self.output / relative
            if relative.suffix == ".html" and relative not in allowed:
                self.assertTrue(stage_site.metadata(published.read_text()).noindex)
            else:
                self.assertEqual(published.read_bytes(), original)

    def test_local_absolute_and_same_site_links_normalize_query_and_hash(self):
        self.page("index.html", '''
            <a href="./one/?v=2&amp;q=3#scene">One</a>
            <a href="/pols4728/two.html#plot">Two</a>
            <a href="https://alexanderthclark.github.io/pols4728/three/?draft=1">Three</a>
            <a href="#top">Top</a>
            <a href="https://elsewhere.example/missing.html">External</a>
            <a href="mailto:test@example.com">Mail</a>
            <a href="missing.pdf">PDF</a>
            <img src="unlisted/index.html">
        ''')
        for path in ["one/index.html", "two.html", "three/index.html", "unlisted/index.html"]:
            self.page(path)
        allowed, count = self.stage()
        self.assertEqual(allowed, {Path(p) for p in ["index.html", "one/index.html", "two.html", "three/index.html"]})
        self.assertEqual(count, 1)

    def test_existing_noindex_is_idempotent_and_other_directives_survive(self):
        self.page("index.html", '<a href="already-hidden.html">Linked but hidden</a>')
        preserved = '<meta content="nofollow, noindex" name="robots"><meta name="description" content="Description">'
        linked = self.page("already-hidden.html", head=preserved)
        unlinked = self.page("hidden.html", head=preserved)
        extra = self.page("extra.html", head='<meta name="robots" content="nofollow">')
        self.stage()
        self.assertEqual((self.output / linked.name).read_bytes(), linked.read_bytes())
        self.assertEqual((self.output / unlinked.name).read_bytes(), unlinked.read_bytes())
        updated = (self.output / extra.name).read_text()
        self.assertIn('<meta name="robots" content="nofollow">', updated)
        self.assertEqual(updated.count('content="noindex"'), 1)
        self.assertEqual(stage_site.add_noindex(updated, extra.name), updated)

    def test_missing_linked_html_fails_before_publishing(self):
        self.page("index.html", '<a href="missing/">Missing</a>')
        with self.assertRaisesRegex(ValueError, "HTML link is missing"):
            self.stage()
        self.assertFalse(self.output.exists())

    def test_paths_outside_site_are_rejected_including_encoded_traversal(self):
        for href in ["../outside.html", "/outside.html", "/pols4728/%2e%2e/outside.html"]:
            with self.subTest(href=href):
                self.page("index.html", f'<a href="{href}">Outside</a>')
                with self.assertRaisesRegex(ValueError, "escapes"):
                    self.stage()
                self.assertFalse(self.output.exists())

    def test_external_source_symlink_is_rejected(self):
        self.page("index.html")
        outside = self.root / "outside.html"
        outside.write_text("outside")
        (self.source / "linked.html").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "Unsafe source symlink"):
            self.stage()

    def test_invalid_hidden_html_does_not_publish_partial_output(self):
        self.page("index.html")
        (self.source / "broken.html").write_text("<html><body>Missing head</body></html>")
        with self.assertRaisesRegex(ValueError, "complete head"):
            self.stage()
        self.assertFalse(self.output.exists())

    def test_output_cannot_overwrite_source_or_existing_files(self):
        self.page("index.html")
        for output in [self.source, self.source / "nested", self.root]:
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "must not contain"):
                stage_site.stage_site(self.source, output, SITE_URL)
        self.output.mkdir()
        existing = self.output / "keep.txt"
        existing.write_text("keep")
        with self.assertRaisesRegex(ValueError, "absent or an empty"):
            self.stage()
        self.assertEqual(existing.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
