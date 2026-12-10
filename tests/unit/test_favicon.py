"""The web app has a favicon (no 404 for /favicon.ico in the browser) that the CSP allows."""

from __future__ import annotations

from pathlib import Path

WEB = Path(__file__).resolve().parents[2] / "web"


def test_favicon_is_bundled_and_linked() -> None:
    icon = WEB / "public" / "favicon.svg"
    svg = icon.read_text(encoding="utf-8")
    assert svg.lstrip().startswith("<svg") and "<script" not in svg and "href=" not in svg
    index = (WEB / "index.html").read_text(encoding="utf-8")
    assert '<link rel="icon" type="image/svg+xml" href="/favicon.svg" />' in index
