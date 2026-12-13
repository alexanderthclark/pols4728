#!/usr/bin/env python3
"""Stage a static site, allowing indexing only for the homepage's direct links."""

import argparse
from html.parser import HTMLParser
from pathlib import Path
import posixpath
import re
import shutil
import tempfile
from urllib.parse import unquote, urljoin, urlsplit


class PageMetadata(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []
        self.has_head = False
        self.noindex = False

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if tag == "a" and attributes.get("href") is not None:
            self.links.append(attributes["href"].strip())
        if tag == "head":
            self.has_head = True
        if tag == "meta" and attributes.get("name", "").lower() == "robots":
            directives = re.split(r"[\s,]+", attributes.get("content", "").lower())
            self.noindex |= bool({"noindex", "none"}.intersection(directives))


def metadata(html):
    result = PageMetadata()
    result.feed(html)
    return result


def normalized_path(path):
    """Decode URL escapes before checking path boundaries and traversal."""
    decoded = unquote(path)
    if "\x00" in decoded or "\\" in decoded:
        raise ValueError(f"Invalid URL path: {path!r}")
    return posixpath.normpath("/" + decoded.lstrip("/"))


def homepage_allowlist(source, site_url):
    source = Path(source).resolve()
    parsed_site = urlsplit(site_url)
    if parsed_site.scheme not in {"http", "https"} or not parsed_site.netloc:
        raise ValueError("--site-url must be an absolute HTTP(S) URL")
    if parsed_site.query or parsed_site.fragment or not parsed_site.path.endswith("/"):
        raise ValueError("--site-url must end with / and have no query or fragment")
    prefix = normalized_path(parsed_site.path).rstrip("/")
    homepage = source / "index.html"
    if not homepage.is_file():
        raise ValueError(f"Missing homepage: {homepage}")
    allowlist = {Path("index.html")}
    for href in metadata(homepage.read_text(encoding="utf-8")).links:
        destination = urlsplit(urljoin(site_url, href))
        if destination.scheme not in {"http", "https"}:
            continue
        if (destination.scheme.lower(), destination.netloc.lower()) != (
            parsed_site.scheme.lower(), parsed_site.netloc.lower()
        ):
            continue
        path = normalized_path(destination.path)
        if prefix and path != prefix and not path.startswith(prefix + "/"):
            raise ValueError(f"Homepage link escapes the site directory: {href!r}")
        relative = path[len(prefix):].lstrip("/") if prefix else path.lstrip("/")
        target = (source / relative).resolve()
        if not target.is_relative_to(source):
            raise ValueError(f"Homepage link escapes the source directory: {href!r}")
        if destination.path.endswith("/") or target.is_dir():
            target /= "index.html"
        elif not target.suffix and not target.is_file():
            target /= "index.html"
        if target.suffix.lower() not in {".html", ".htm"}:
            continue
        if not target.is_file():
            raise ValueError(f"Homepage HTML link is missing: {href!r}")
        allowlist.add(target.relative_to(source))
    return allowlist


def add_noindex(html, label):
    page = metadata(html)
    if page.noindex:
        return html
    closing_head = re.search(r"</head\s*>", html, re.IGNORECASE)
    if not page.has_head or closing_head is None:
        raise ValueError(f"Cannot add noindex without a complete head element: {label}")
    insertion = '<meta name="robots" content="noindex">\n'
    return html[:closing_head.start()] + insertion + html[closing_head.start():]


def stage_site(source, output, site_url):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_dir():
        raise ValueError(f"Source directory does not exist: {source}")
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Source and output directories must not contain one another")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output must be absent or an empty directory: {output}")
    # Do not copy a symlink's external contents or publish a broken symlink.
    for entry in source.rglob("*"):
        if entry.is_symlink() and (not entry.resolve().is_relative_to(source) or not entry.exists()):
            raise ValueError(f"Unsafe source symlink: {entry}")
    allowlist = homepage_allowlist(source, site_url)
    output.parent.mkdir(parents=True, exist_ok=True)
    hidden_count = 0
    with tempfile.TemporaryDirectory(prefix=".stage-site-", dir=output.parent) as temporary:
        staged = Path(temporary) / "site"
        shutil.copytree(source, staged)
        for page in staged.rglob("*"):
            if not page.is_file() or page.suffix.lower() not in {".html", ".htm"}:
                continue
            relative = page.relative_to(staged)
            if relative in allowlist:
                continue
            html = page.read_text(encoding="utf-8")
            updated = add_noindex(html, relative)
            if updated != html:
                page.write_text(updated, encoding="utf-8")
            hidden_count += 1
        if output.exists():
            output.rmdir()
        staged.rename(output)
    return allowlist, hidden_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--site-url", required=True)
    args = parser.parse_args()
    try:
        allowed, hidden = stage_site(args.source, args.output, args.site_url)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Site staging failed: {error}\n")
    print(f"Staged site: {len(allowed)} homepage/direct-link pages; {hidden} other HTML pages marked noindex.")


if __name__ == "__main__":
    main()
