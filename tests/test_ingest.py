import re
from pathlib import Path

import pytest

from src.ingest import (CORPUS_DIR, chunk_document, ingest_corpus, parse_document,
                        est_tokens)


def test_manual_steps_stay_intact(cfg):
    doc = parse_document(CORPUS_DIR / "manuals" / "MAN-T03-OLD.md")
    chunks = chunk_document(doc, cfg["chunking"])
    text = "\n".join(c["chunk_text"] for c in chunks)
    for step in ["Unplug the router.", "Keep holding for 10 seconds until the LED blinks amber."]:
        assert step in text


def test_long_manual_splits_on_step_boundaries_with_overlap(cfg):
    steps = "\n".join(f"{i}. Step number {i} explains action {i} in detail for the customer." for i in range(1, 61))
    body = "# Long procedure\n\n## Procedure\n" + steps + "\n"
    doc = {"doc_id": "TEST-LONG", "doc_type": "manual", "title": "Long procedure", "body": body,
           "source_path": "x", "product": "NW-R200", "version": "v1", "published_date": "2024-01-01",
           "access_tier": "public", "topic_key": "t", "status": "current", "risk": "low"}
    chunks = chunk_document(doc, cfg["chunking"])
    assert len(chunks) > 1
    for c in chunks:
        assert est_tokens(c["chunk_text"]) <= cfg["chunking"]["manual"]["max_tokens"] + 60
        lines = [l for l in c["chunk_text"].splitlines() if re.match(r"^\d+\. ", l)]
        for line in lines:
            assert line in body, "a step was cut in half"
    # consecutive chunks share at least one step (overlap)
    first_last = [int(re.match(r"^(\d+)\.", l).group(1))
                  for l in chunks[0]["chunk_text"].splitlines() if re.match(r"^\d+\. ", l)][-1]
    second_first = [int(re.match(r"^(\d+)\.", l).group(1))
                    for l in chunks[1]["chunk_text"].splitlines() if re.match(r"^\d+\. ", l)][0]
    assert second_first <= first_last


def test_wiki_chunks_keep_section_titles(cfg):
    doc = parse_document(CORPUS_DIR / "wiki" / "WIKI-T01.md")
    chunks = chunk_document(doc, cfg["chunking"])
    titles = " ".join(c["section_title"] for c in chunks)
    assert "Symptoms" in titles or "Cause" in titles


def test_ticket_is_one_chunk_with_resolution(cfg):
    doc = parse_document(CORPUS_DIR / "tickets" / "TKT-T01.md")
    chunks = chunk_document(doc, cfg["chunking"])
    assert len(chunks) == 1
    assert "Resolution:" in chunks[0]["chunk_text"]


def test_error_codes_skus_and_versions_extracted(cfg):
    chunks = ingest_corpus(cfg)
    e4021 = [c for c in chunks if c["doc_id"] == "MAN-T01"][0]
    assert "E-4021" in e4021["error_codes"]
    s50 = [c for c in chunks if c["doc_id"] == "WIKI-T17"][0]
    assert "NW-S50-4TB" in s50["skus"]
    rel = [c for c in chunks if c["doc_id"] == "REL-T03"][0]
    assert "v2.3" in rel["versions"]


def test_every_chunk_has_required_metadata(cfg):
    required = {"chunk_id", "doc_id", "doc_type", "product", "version", "published_date",
                "access_tier", "section_title", "source_path", "chunk_text", "topic_key"}
    for c in ingest_corpus(cfg):
        assert required <= set(c), c["chunk_id"]


def test_no_empty_or_oversize_chunks(cfg):
    max_manual = cfg["chunking"]["manual"]["max_tokens"]
    for c in ingest_corpus(cfg):
        assert c["chunk_text"].strip()
        limit = max_manual if c["doc_type"] in ("manual", "release_notes") else 800
        assert c["tokens"] <= limit + 5, c["chunk_id"]
