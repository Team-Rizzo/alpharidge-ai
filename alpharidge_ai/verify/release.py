"""Whether a page or a quote is a company's own release: the release wire the page credits as
its provider or author, or a wire dateline near the top of its text."""
from __future__ import annotations

import re
from typing import Optional
from urllib.parse import urlsplit

from alpharidge_ai.schema.types import WIRE_NAMES, official_release
from alpharidge_ai.verify.dates import ld_nodes

# The dateline a wire puts on its releases, and the wire it names; or a release's own heading.
_DATELINE = re.compile(
    r"\((globe ?newswire|business ?wire|access ?newswire|accesswire|ein ?presswire)\)"
    r"|\((newsfile) corp\b|/(prnewswire|globenewswire|einpresswire)[-/]|\b(for immediate release)\b",
    re.I)
_DATELINE_HEAD = 1500
# Wire names a credit may carry inside a longer name ("Cision PR Newswire", "GlobeNewswire,
# Inc."); the generic ones count only as the whole name.
_INNER = sorted(WIRE_NAMES - {"newswire", "newsfile"}, key=len, reverse=True)


def _wire(name: str) -> Optional[str]:
    name = re.sub(r"[^a-z]", "", name.lower()).removesuffix("corp")
    if name in WIRE_NAMES:
        return name
    return next((w for w in _INNER if w in name), None)


def _host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def wire_credit(html: str) -> Optional[str]:
    """The release wire a page credits as its provider, author or creator ("PR Newswire" on a
    copy elsewhere), as its WIRE_NAMES name; None when it credits none."""
    for node in ld_nodes(html or ""):
        for key in ("provider", "author", "creator"):
            got = node.get(key)
            for p in got if isinstance(got, list) else [got]:
                if isinstance(p, str):
                    p = {"name": p}
                if not isinstance(p, dict):
                    continue
                name = _wire(str(p.get("name") or ""))
                if name:
                    return name
                hit = WIRE_NAMES.intersection(_host(str(p.get("url") or "")).split("."))
                if hit:
                    return min(hit)
    return None


def dateline_wire(text: Optional[str]) -> Optional[str]:
    """The wire named by a release dateline near the top of `text` ("release" for a
    release's own "For immediate release" heading), else None."""
    m = _DATELINE.search((text or "")[:_DATELINE_HEAD])
    if m is None:
        return None
    return "release" if m.group(m.lastindex).lower() == "for immediate release" else _wire(
        m.group(m.lastindex))


def page_release(html: str, text: str) -> Optional[str]:
    """The wire a fetched page is a release of, by its credit or its dateline, else None."""
    return wire_credit(html) or dateline_wire(text)


def claim_release(claim) -> Optional[str]:
    """What marks a claim as cited from a release without its page: a release wire's or an
    investor-relations address, or a wire dateline in its quote."""
    if official_release(str(claim.source_url or ""), ir_min_labels=3):
        return "address"
    return dateline_wire(claim.quote)
