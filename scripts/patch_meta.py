"""Patch Streamlit's static index.html and favicon during Docker build so link previews
(LinkedIn, Slack, WhatsApp, etc.) show 'Contract Copilot' instead of 'Streamlit'.
"""
from __future__ import annotations

import pathlib
import shutil
import sys

import streamlit

META_BLOCK = """<title>Contract Copilot</title>
    <meta name="description" content="Free contract and lease review copilot — flags risky clauses before signing. PII stripped locally, nothing stored." />
    <meta property="og:title" content="Contract Copilot — Contract &amp; Lease Review" />
    <meta property="og:description" content="Flag risky clauses in leases and contracts before signing. PII stripped locally, nothing stored." />
    <meta property="og:type" content="website" />
    <meta property="og:image" content="/favicon.png" />"""


def patch(static_dir: pathlib.Path, favicon_src: pathlib.Path) -> None:
    idx = static_dir / "index.html"
    html = idx.read_text(encoding="utf-8")
    if "<title>Streamlit</title>" in html:
        idx.write_text(html.replace("<title>Streamlit</title>", META_BLOCK, 1), encoding="utf-8")
    if favicon_src.is_file():
        shutil.copyfile(favicon_src, static_dir / "favicon.png")


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parent.parent
    st_static = pathlib.Path(streamlit.__file__).parent / "static"
    target = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else st_static
    patch(target, root / "assets" / "favicon.png")
    print(f"Patched metadata and favicon in {target}")
