"""
MARK-3 Browser Helper
=====================
Opens research tabs (Google, Wikipedia, and optional Google Images)
in the user's default web browser.
"""

from __future__ import annotations

import re
import urllib.parse
import webbrowser

_IMAGE_HINT_PATTERN = re.compile(
    r"\b(?:who\s+(?:is|was|are|were)|image|images|photo|photos|picture|pictures|"
    r"look\s+like|diagram|map|architecture|landmark|person|place)\b",
    re.IGNORECASE,
)


def needs_images(query: str) -> bool:
    """Return True when the query is likely to benefit from visual image results."""
    return bool(_IMAGE_HINT_PATTERN.search(query or ""))


def open_research_tabs(query: str, include_images: bool | None = None) -> list[str]:
    """Open Google, Wikipedia, and (if needed) Google Images for *query*."""
    encoded = urllib.parse.quote_plus((query or "").strip())
    if not encoded:
        return []

    urls = [
        f"https://www.google.com/search?q={encoded}",
        f"https://en.wikipedia.org/wiki/Special:Search?search={encoded}",
    ]
    show_images = needs_images(query) if include_images is None else include_images
    if show_images:
        urls.append(f"https://www.google.com/search?tbm=isch&q={encoded}")

    for url in urls:
        webbrowser.open(url, new=2)
    return urls
