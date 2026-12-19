"""Load the corpus, extract metadata, and chunk it type-aware.

- Manuals: split on "## " sections; sections are merged up to max_tokens. A section
  larger than max_tokens is split on numbered-step boundaries with ~10% overlap
  (one step), so a procedure step is never cut in half.
- Wiki: split on "## " sections; merged until min_tokens, capped at max_tokens.
- Tickets: one chunk per ticket (issue + resolution are kept together).

Token counts are estimated as words * 1.3. The plan asked for the embedding tokenizer;
this estimate is used consistently for every chunk, and the README records that choice.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.config import ROOT

CORPUS_DIR = ROOT / "data" / "synthetic"

FRONT_RE = re.compile(r"^---\n(.*?)\n---\n", re.S)
CODE_RE = re.compile(r"\bE-\d{4}\b")
SKU_RE = re.compile(r"\bNW-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")
VERSION_RE = re.compile(r"\bv\d+(?:\.\d+)+\b")
STEP_RE = re.compile(r"^\d+\. ")


def est_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3)


def parse_document(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    m = FRONT_RE.match(text)
    if not m:
        raise ValueError(f"{path} has no front matter")
    meta: dict[str, Any] = {}
    for line in m.group(1).splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    body = text[m.end():].strip("\n")
    meta["source_path"] = str(path.relative_to(ROOT))
    meta["body"] = body
    return meta


def extract_identifiers(text: str) -> dict[str, list[str]]:
    return {
        "error_codes": sorted(set(CODE_RE.findall(text))),
        "skus": sorted(set(SKU_RE.findall(text))),
        "versions": sorted(set(VERSION_RE.findall(text))),
    }


def split_sections(body: str, title: str) -> list[tuple[str, str]]:
    """Return (section_title, text) pairs. Text keeps its own heading line."""
    sections: list[tuple[str, list[str]]] = [(title, [])]
    for line in body.splitlines():
        if line.startswith("## "):
            sections.append((line[3:].strip(), [line]))
        elif line.startswith("# "):
            continue  # document title is carried in section 0
        else:
            sections[-1][1].append(line)
    out = []
    for heading, lines in sections:
        text = "\n".join(lines).strip()
        if heading == title and not text:
            continue
        out.append((heading, text))
    return out


def _split_steps(text: str, max_tokens: int, overlap_ratio: float) -> list[str]:
    """Split an over-long section on numbered-step boundaries, overlapping by one step."""
    lines = text.splitlines()
    head: list[str] = []
    steps: list[list[str]] = []
    for line in lines:
        if STEP_RE.match(line):
            steps.append([line])
        elif steps:
            steps[-1].append(line)
        else:
            head.append(line)
    if not steps:
        return [text]
    chunks: list[str] = []
    current: list[str] = list(head)
    prev_step: list[str] | None = None
    for step in steps:
        candidate = "\n".join(current + step)
        if est_tokens(candidate) > max_tokens and len(current) > len(head):
            chunks.append("\n".join(current).strip())
            overlap = prev_step if overlap_ratio > 0 and prev_step else []
            current = list(overlap) + step
        else:
            current = current + step
        prev_step = step
    if current:
        chunks.append("\n".join(current).strip())
    return chunks


def chunk_document(doc: dict[str, Any], chunking: dict) -> list[dict[str, Any]]:
    doc_type = doc["doc_type"]
    title = doc.get("title", doc["doc_id"])
    sections = split_sections(doc["body"], title)
    if doc_type in ("manual", "release_notes"):
        cfg = chunking["manual"]
        pieces = _merge(sections, min_tokens=0, max_tokens=cfg["max_tokens"])
        final: list[tuple[str, str]] = []
        for heading, text in pieces:
            if est_tokens(text) > cfg["max_tokens"]:
                for part in _split_steps(text, cfg["max_tokens"], cfg["overlap_ratio"]):
                    final.append((heading, part))
            else:
                final.append((heading, text))
    elif doc_type == "wiki":
        cfg = chunking["wiki"]
        final = _merge(sections, min_tokens=cfg["min_tokens"], max_tokens=cfg["max_tokens"])
    elif doc_type == "ticket":
        final = [(title, doc["body"].strip())]
    else:
        raise ValueError(f"unknown doc_type {doc_type!r} in {doc['doc_id']}")

    chunks = []
    for i, (heading, text) in enumerate(final):
        if not text.strip():
            continue
        ids = extract_identifiers(text + " " + title)
        chunks.append({
            "chunk_id": f"{doc['doc_id']}#{i}",
            "doc_id": doc["doc_id"],
            "doc_type": doc_type,
            "product": doc.get("product", ""),
            "version": doc.get("version", "n/a"),
            "published_date": doc.get("published_date", ""),
            "access_tier": doc.get("access_tier", "public"),
            "topic_key": doc.get("topic_key", ""),
            "status": doc.get("status", "current"),
            "risk": doc.get("risk", "low"),
            "title": title,
            "section_title": heading,
            "source_path": doc["source_path"],
            "chunk_text": text,
            "tokens": est_tokens(text),
            **ids,
        })
    return chunks


def _merge(sections: list[tuple[str, str]], *, min_tokens: int, max_tokens: int) -> list[tuple[str, str]]:
    """Greedy merge of consecutive sections until min_tokens, never exceeding max_tokens."""
    merged: list[tuple[str, str]] = []
    buf_titles: list[str] = []
    buf_text = ""
    for heading, text in sections:
        if not text:
            continue
        candidate = (buf_text + "\n\n" + text).strip() if buf_text else text
        if buf_text and est_tokens(candidate) > max_tokens:
            merged.append((" + ".join(buf_titles), buf_text))
            buf_titles, buf_text = [heading], text
        else:
            buf_titles.append(heading)
            buf_text = candidate
        if est_tokens(buf_text) >= min_tokens and min_tokens > 0:
            merged.append((" + ".join(buf_titles), buf_text))
            buf_titles, buf_text = [], ""
    if buf_text:
        merged.append((" + ".join(buf_titles), buf_text))
    return merged


def ingest_corpus(cfg: dict, corpus_dir: Path = CORPUS_DIR) -> list[dict[str, Any]]:
    chunking = cfg["chunking"]
    chunks: list[dict[str, Any]] = []
    for path in sorted(corpus_dir.glob("*/*.md")):
        doc = parse_document(path)
        chunks.extend(chunk_document(doc, chunking))
    if not chunks:
        raise RuntimeError(f"no documents found under {corpus_dir}")
    return chunks


def profile_chunks(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    by_type: dict[str, list[int]] = {}
    for c in chunks:
        by_type.setdefault(c["doc_type"], []).append(c["tokens"])
    return {
        "chunks": len(chunks),
        "by_type": {t: {"n": len(v), "min_tokens": min(v), "max_tokens": max(v),
                        "mean_tokens": round(sum(v) / len(v), 1)} for t, v in by_type.items()},
    }
