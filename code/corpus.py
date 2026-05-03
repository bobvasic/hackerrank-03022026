"""Corpus loader and chunker.

Parses the 774 markdown support docs in `data/`, extracts YAML frontmatter
(title, source_url, last_modified), splits each doc into ~800-token chunks by
markdown sections, and yields `CorpusChunk` objects.

Per-company sharding ensures retrieval never leaks across ecosystems
(answering a Visa question with a HackerRank doc would be a graded failure).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List

import frontmatter

from schemas import CorpusChunk

# Companies the corpus supports. The first segment under data/ identifies the company.
COMPANY_DIRS = {
    "hackerrank": "HackerRank",
    "claude": "Claude",
    "visa": "Visa",
}


def _split_into_sections(body: str) -> List[tuple[str, str]]:
    """Split markdown into (heading, body) sections by ## or ### headings.

    Falls back to a single section when no headings are present.
    """
    if not body.strip():
        return []
    # Split on headings while keeping them; treat top-of-file content as
    # an implicit "Overview" section.
    sections: List[tuple[str, str]] = []
    current_heading = "Overview"
    current_buf: List[str] = []
    for line in body.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*?)\s*$", line)
        if m:
            if current_buf:
                sections.append((current_heading, "\n".join(current_buf).strip()))
                current_buf = []
            current_heading = m.group(2).strip() or "Section"
        else:
            current_buf.append(line)
    if current_buf:
        sections.append((current_heading, "\n".join(current_buf).strip()))
    return [(h, b) for h, b in sections if b]


def _chunk_text(text: str, max_chars: int = 1800) -> List[str]:
    """Split a section into ~chunk-sized pieces on paragraph boundaries.

    Roughly 1800 chars ~= 450 tokens, so retrieved top-5 fits comfortably
    in Claude's context with room for the prompt + ticket.
    """
    if len(text) <= max_chars:
        return [text]
    paragraphs = re.split(r"\n\s*\n", text)
    chunks: List[str] = []
    buf: List[str] = []
    cur = 0
    for para in paragraphs:
        plen = len(para)
        if cur + plen > max_chars and buf:
            chunks.append("\n\n".join(buf).strip())
            buf = [para]
            cur = plen
        else:
            buf.append(para)
            cur += plen
    if buf:
        chunks.append("\n\n".join(buf).strip())
    return [c for c in chunks if c]


def _company_for_path(p: Path, data_root: Path) -> str:
    rel = p.relative_to(data_root)
    first = rel.parts[0]
    return COMPANY_DIRS.get(first, "Unknown")


def load_corpus(data_root: Path) -> List[CorpusChunk]:
    """Walk data/ recursively, parse every .md, return all chunks."""
    chunks: List[CorpusChunk] = []
    for md_path in sorted(data_root.rglob("*.md")):
        try:
            post = frontmatter.load(md_path)
        except Exception:
            # Skip malformed files rather than crash the indexer.
            continue
        meta = post.metadata or {}
        title = str(meta.get("title", md_path.stem)).strip()
        source_url = str(meta.get("source_url", "")).strip()
        body = post.content or ""
        company = _company_for_path(md_path, data_root)
        rel_path = str(md_path.relative_to(data_root))

        sections = _split_into_sections(body)
        if not sections:
            continue
        for heading, sec_body in sections:
            for piece in _chunk_text(sec_body):
                # Prepend the section heading and doc title to give retrieval
                # extra signal at minimal token cost.
                augmented = f"# {title}\n## {heading}\n\n{piece}"
                chunks.append(
                    CorpusChunk(
                        company=company,
                        title=title,
                        source_url=source_url,
                        path=rel_path,
                        text=augmented,
                        section=heading,
                    )
                )
    return chunks


def shard_by_company(chunks: List[CorpusChunk]) -> Dict[str, List[CorpusChunk]]:
    """Group chunks by company so retrieval never crosses ecosystems."""
    out: Dict[str, List[CorpusChunk]] = {}
    for c in chunks:
        out.setdefault(c.company, []).append(c)
    return out


__all__ = ["load_corpus", "shard_by_company", "CorpusChunk", "COMPANY_DIRS"]
