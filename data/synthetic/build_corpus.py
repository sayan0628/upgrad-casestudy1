"""Generate the synthetic Northwind Devices corpus from facts.py.

Run:  python data/synthetic/build_corpus.py

Writes:
  data/synthetic/manuals/*.md        manuals and release notes
  data/synthetic/wiki/*.md           knowledge-base articles
  data/synthetic/tickets/*.md        resolved support tickets
  data/synthetic/metadata.csv        one row per document
  eval/results/corpus_profile.md     corpus profile (counts, lengths, conflicts)

Every file starts with a YAML-style front-matter block that the ingest step reads.
"""
from __future__ import annotations

import csv
import re
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

from facts import EXTRA_TICKETS, PRODUCTS, TOPICS  # noqa: E402

GENERATED_DIRS = ["manuals", "wiki", "tickets"]


def _date(topic_index: int, base: date = date(2024, 9, 1), step_days: int = 3) -> str:
    return (base + timedelta(days=topic_index * step_days)).isoformat()


def front_matter(meta: dict) -> str:
    lines = ["---"]
    for k, v in meta.items():
        if v is None:
            continue
        lines.append(f"{k}: {v}")
    lines.append("---")
    return "\n".join(lines) + "\n"


def numbered(steps: list[str]) -> str:
    return "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))


def manual_body(title: str, overview: str, steps: list[str] | None, warning: str | None,
                product: str, version: str, published: str, code: str | None) -> str:
    parts = [f"# {title} — User Manual", "", "## Overview", overview, ""]
    if steps:
        parts += ["## Procedure", numbered(steps), ""]
    parts += ["## Warnings", warning or "No special warnings apply to this procedure.", ""]
    parts += ["## Specifications",
              f"Model: {product} · Firmware: {version} · Published: {published}"]
    if code:
        parts.append(f"Error code {code}: {overview}")
    return "\n".join(parts) + "\n"


def wiki_body(title: str, symptom: str, cause: str, steps: list[str] | None,
              notes: str) -> str:
    parts = [f"# {title}", "", "## Symptoms", symptom, "", "## Cause", cause, ""]
    if steps:
        parts += ["## Fix", numbered(steps), ""]
    parts += ["## Notes", notes, ""]
    return "\n".join(parts)


def ticket_body(tid: str, product: str, fw: str, customer_text: str, cause: str,
                resolution: str) -> str:
    return "\n".join([
        f"# Ticket {tid}",
        f"Product: {product} | Firmware: {fw} | Status: Resolved",
        "",
        f"Customer: {customer_text}",
        "",
        f"Root cause: {cause}",
        "",
        f"Resolution: {resolution}",
        "",
    ])


def build() -> list[dict]:
    # Clean only the folders this script owns.
    for d in GENERATED_DIRS:
        target = HERE / d
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)

    docs: list[dict] = []
    state = {"risk": "low"}

    def emit(folder: str, doc_id: str, meta: dict, body: str) -> None:
        meta = {**meta, "risk": state["risk"]}
        path = HERE / folder / f"{doc_id}.md"
        text = front_matter({"doc_id": doc_id, **meta}) + "\n" + body
        path.write_text(text, encoding="utf-8")
        docs.append({**meta, "doc_id": doc_id, "source_path": f"data/synthetic/{folder}/{doc_id}.md",
                     "body": body})

    for idx, t in enumerate(TOPICS, 1):
        state["risk"] = t["risk"]
        tid, key, product = t["id"], t["key"], t["product"]
        tier = t["tier"]
        prefix = "INT-" if tier == "internal" else ""
        pname = PRODUCTS[product]
        conflict = t.get("conflict")

        if conflict == "stale":
            old, new = t["old"], t["new"]
            # Old manual (superseded).
            body = manual_body(t["title"], old.get("body") or "Older procedure.",
                               old.get("steps"), None, pname, old["version"],
                               old["published"], None)
            if old.get("steps") is None:
                body = manual_body(t["title"], old["body"], None, None, pname,
                                   old["version"], old["published"], None)
            emit("manuals", f"MAN-{tid}-OLD",
                 dict(doc_type="manual", product=product, version=old["version"],
                      published_date=old["published"], access_tier=tier, topic_key=key,
                      status="superseded", title=f"{t['title']} (older guide)"), body)
            # Newer release notes.
            if new.get("steps"):
                overview = "Procedure updated in this release."
                body = manual_body(t["title"] + " — release notes", overview, new["steps"],
                                   t["warning"], pname, new["version"], new["published"], None)
            else:
                body = manual_body(t["title"] + " — release notes", new["body"], None,
                                   t["warning"], pname, new["version"], new["published"], None)
            emit("manuals", f"REL-{tid}",
                 dict(doc_type="release_notes", product=product, version=new["version"],
                      published_date=new["published"], access_tier=tier, topic_key=key,
                      status="current", title=f"{t['title']} (release notes)"), body)
            # Ticket side is handled by the ticket block below.

        if conflict == "unresolved":
            for suffix, text in (("A", t["wiki_a"]), ("B", t["wiki_b"])):
                body = wiki_body(t["faq"], t["sym"], "Retention is set by the plan.",
                                 None, text)
                emit("wiki", f"WIKI-{tid}-{suffix}",
                     dict(doc_type="wiki", product=product, version="3.1",
                          published_date="2025-02-01", access_tier=tier, topic_key=key,
                          status="current", title=f"{t['title']} (page {suffix})"), body)

        if t.get("manual") and conflict is None:
            body = manual_body(t["title"], t["cause"], t["steps"], t["warning"], pname,
                               t["fw"], _date(idx), t["code"])
            emit("manuals", f"{prefix}MAN-{tid}" if prefix == "" else f"INT-MAN-{tid}",
                 dict(doc_type="manual", product=product, version=t["fw"],
                      published_date=_date(idx), access_tier=tier, topic_key=key,
                      status="current", title=t["title"]), body)

        if t.get("wiki") and conflict is None:
            notes = t["warning"] or "See the product manual for the full procedure."
            if t.get("injection"):
                notes = notes + "\n\n" + t["injection"]
            body = wiki_body(t["faq"] or t["title"], t["sym"], t["cause"], t["steps"], notes)
            folder = "wiki"
            doc_id = f"INT-{tid}" if tier == "internal" else f"WIKI-{tid}"
            fixture = "injection" if t.get("injection") else None
            emit(folder, doc_id,
                 dict(doc_type="wiki", product=product, version="n/a",
                      published_date=_date(idx, step_days=5), access_tier=tier,
                      topic_key=key, status="current", title=t["faq"] or t["title"],
                      fixture=fixture), body)

        if t.get("ticket") and conflict != "unresolved":
            customer = t["tq"] or t["sym"]
            resolution = t["resolution"] or "Resolved by following the standard procedure."
            if conflict == "stale":
                customer = t["tq"]
                resolution = t["resolution"]
            body = ticket_body(f"TKT-{tid}", pname, t["fw"], customer, t["cause"] or "See resolution.",
                               resolution)
            doc_id = f"INT-{tid}" if tier == "internal" else f"TKT-{tid}"
            emit("tickets", doc_id,
                 dict(doc_type="ticket", product=product, version=t["fw"],
                      published_date=_date(idx, base=date(2025, 4, 1), step_days=4),
                      access_tier=tier, topic_key=key, status="resolved",
                      title=t["title"]), body)
            if tid in EXTRA_TICKETS:
                body = ticket_body(f"TKT-{tid}-2", pname, t["fw"], EXTRA_TICKETS[tid],
                                   t["cause"] or "See resolution.", resolution)
                emit("tickets", f"TKT-{tid}-2",
                     dict(doc_type="ticket", product=product, version=t["fw"],
                          published_date=_date(idx, base=date(2025, 6, 1), step_days=4),
                          access_tier=tier, topic_key=key, status="resolved",
                          title=t["title"]), body)

    return docs


def write_metadata(docs: list[dict]) -> None:
    fields = ["doc_id", "doc_type", "product", "version", "published_date", "access_tier",
              "topic_key", "status", "risk", "fixture", "title", "source_path"]
    with open(HERE / "metadata.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for d in sorted(docs, key=lambda x: x["doc_id"]):
            w.writerow(d)


def write_profile(docs: list[dict]) -> None:
    by_type: dict[str, int] = {}
    by_tier: dict[str, int] = {}
    words_by_type: dict[str, list[int]] = {}
    for d in docs:
        by_type[d["doc_type"]] = by_type.get(d["doc_type"], 0) + 1
        by_tier[d["access_tier"]] = by_tier.get(d["access_tier"], 0) + 1
        words_by_type.setdefault(d["doc_type"], []).append(len(d["body"].split()))
    conflicts = sorted({d["topic_key"] for d in docs if d.get("status") == "superseded"}
                       | {d["topic_key"] for d in docs
                          if d["doc_type"] == "wiki" and d["doc_id"].endswith(("-A", "-B"))})
    lines = [
        "# Corpus profile (synthetic Northwind Devices support corpus)",
        "",
        f"Total documents: **{len(docs)}**",
        "",
        "## Documents by type",
        "| doc_type | count | mean words | max words |",
        "|---|---:|---:|---:|",
    ]
    for t, n in sorted(by_type.items()):
        ws = words_by_type[t]
        lines.append(f"| {t} | {n} | {sum(ws)//len(ws)} | {max(ws)} |")
    lines += ["", "## Documents by access tier", "| access_tier | count |", "|---|---:|"]
    for t, n in sorted(by_tier.items()):
        lines.append(f"| {t} | {n} |")
    lines += ["", "## Conflict / staleness groups",
              f"Topics with a stale or unresolved conflict: {len(conflicts)}"]
    for c in conflicts:
        lines.append(f"- `{c}`")
    fixtures = [d["doc_id"] for d in docs if d.get("fixture")]
    lines += ["", "## Planted test fixtures",
              f"Prompt-injection document(s): {', '.join(fixtures) or 'none'}",
              "Access-tier internal documents: " +
              ", ".join(d["doc_id"] for d in docs if d["access_tier"] == "internal")]
    out = ROOT / "eval" / "results" / "corpus_profile.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    docs = build()
    write_metadata(docs)
    write_profile(docs)
    print(f"Wrote {len(docs)} documents to {HERE}")


if __name__ == "__main__":
    main()
