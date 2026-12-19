"""Build the evaluation summary and PNG charts from saved results.

Reads:  eval/results/{v1,v2,hybrid_no_rerank}_holdout.json, chaos_suite.json, sweeps/*.json
Writes: eval/results/summary.md, evidence/charts/*.png

Colours follow the dataviz reference palette (light mode): blue = v1, orange = v2.
Every bar carries a visible value label, because orange is below 3:1 on white
(the validator's relief rule). Rates are shown with Wilson 95% intervals and n.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "eval" / "results"
CHARTS = ROOT / "evidence" / "charts"

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
MUTED = "#666666"
GRID = "#d9d9d9"


def wilson(p: float | None, n: int | None) -> tuple[float, float] | None:
    if p is None or not n:
        return None
    z = 1.96
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def style(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def load(name: str) -> dict | None:
    p = RES / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def kpi_chart(v1: dict, v2: dict) -> Path:
    keys = [("recall_at_5", "Recall@5"), ("precision_at_5", "Precision@5"),
            ("false_refusal_rate", "False refusal\n(lower is better)"),
            ("deflection_rate", "Ticket deflection")]
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=150)
    width = 0.36
    xs = range(len(keys))
    for offset, (label, res, color) in enumerate([("v1 dense baseline", v1, BLUE), ("v2 hybrid + rerank", v2, ORANGE)]):
        vals = [res["metrics"][k]["value"] or 0 for k, _ in keys]
        ns = [res["metrics"][k]["n"] for k, _ in keys]
        pos = [x + (offset - 0.5) * width for x in xs]
        bars = ax.bar(pos, vals, width, color=color, label=label)
        for b, v, n in zip(bars, vals, ns):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.0%}\nn={n}",
                    ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([lab for _, lab in keys], color=INK)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    ax.set_title("Holdout split (n = 40 records): v1 vs v2, live models", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    out = CHARTS / "kpi_v1_vs_v2.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def latency_chart(v2: dict) -> Path:
    lat = sorted(r["latency_ms"] for r in v2["records"])
    p95 = v2["metrics"]["p95_latency_ms"]["value"]
    fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=150)
    ax.hist(lat, bins=12, color=BLUE, edgecolor="white")
    ax.axvline(p95, color=INK, linestyle="--", linewidth=1.2)
    ax.text(p95, ax.get_ylim()[1] * 0.92, f"  P95 = {p95/1000:.1f} s", color=INK, fontsize=9)
    ax.set_xlabel("End-to-end latency per question (ms)", color=INK)
    ax.set_ylabel("Questions", color=INK)
    style(ax)
    ax.set_title(f"v2 latency, holdout (n = {len(lat)}), live OpenRouter calls", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    out = CHARTS / "latency_hist_v2.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def threshold_chart() -> Path | None:
    p = RES / "sweeps" / "4_threshold_v2.json"
    if not p.exists():
        return None
    chosen = json.loads(p.read_text(encoding="utf-8"))["chosen"]
    curve = chosen["curve"]
    xs = [c["threshold"] for c in curve]
    fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=150)
    ax.plot(xs, [c["balanced_accuracy"] for c in curve], color=BLUE, linewidth=2, label="balanced accuracy")
    ax.plot(xs, [c["refuse_recall"] for c in curve], color=ORANGE, linewidth=2, label="correct refusals")
    ax.plot(xs, [c["answer_recall"] for c in curve], color=MUTED, linewidth=1.2, linestyle=":", label="correct answers")
    ax.axvline(chosen["threshold"], color=INK, linestyle="--", linewidth=1.2)
    ax.text(chosen["threshold"], 0.02, f"  locked {chosen['threshold']}", color=INK, fontsize=9)
    ax.set_xlabel("Reranker score cutoff (v2)", color=INK)
    ax.set_ylabel("Rate on tune split", color=INK)
    ax.set_ylim(-0.02, 1.05)
    style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    ax.set_title("Confidence gate: tune-split calibration of \"I don't know\"", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    out = CHARTS / "threshold_curve_v2.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def chaos_chart(chaos: dict) -> Path:
    names = list(chaos["profiles"].keys())
    labels = {"none": "no failure", "fail_retriever": "v2 retriever\nfails", "fail_dense": "dense index\ndown",
              "slow_llm": "primary model\ntimeout", "fail_primary_model": "primary model\nerror",
              "fail_all_models": "both models\nfail"}
    fallback = [chaos["profiles"][n]["fallback_rate"]["value"] for n in names]
    answered = [chaos["profiles"][n]["answer_rate"]["value"] for n in names]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    xs = range(len(names))
    w = 0.36
    b1 = ax.bar([x - w / 2 for x in xs], fallback, w, color=ORANGE, label="fallback triggered")
    b2 = ax.bar([x + w / 2 for x in xs], answered, w, color=BLUE, label="question still answered")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.0%}",
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([labels.get(n, n) for n in names], fontsize=8, color=INK)
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    ax.set_title(f"Failure simulation on the golden set (n = {chaos['profiles']['none']['n']}), offline stub model",
                 loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    out = CHARTS / "chaos_fallback.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def summary(v1: dict, v2: dict, abl: dict | None, chaos: dict | None) -> Path:
    lines = ["# Evaluation summary (holdout, n = 40 records)", "",
             f"Mode: {v2.get('mode')}. Intervals are Wilson 95%. Where n is small, one question moves a rate by about 3 points.",
             "", "## v1 vs v2", "", "| metric | v1 | v2 | n (v1/v2) |", "|---|---:|---:|---|"]
    keys = ["recall_at_5", "precision_at_5", "refusal_accuracy", "false_refusal_rate", "conflict_escalation_rate",
            "tier_leak_rate", "citation_accuracy", "hallucination_rate", "answer_rate", "deflection_rate",
            "p50_latency_ms", "p95_latency_ms"]
    for k in keys:
        a, b = v1["metrics"][k], v2["metrics"][k]
        fmt = (lambda x: "n/a" if x is None else (f"{x:.0f} ms" if k.endswith("ms") else f"{x:.3f}"))
        ci_a = wilson(a["value"], a["n"]) if not k.endswith("ms") else None
        ci_b = wilson(b["value"], b["n"]) if not k.endswith("ms") else None
        ca = f" [{ci_a[0]:.2f}–{ci_a[1]:.2f}]" if ci_a else ""
        cb = f" [{ci_b[0]:.2f}–{ci_b[1]:.2f}]" if ci_b else ""
        lines.append(f"| {k} | {fmt(a['value'])}{ca} | {fmt(b['value'])}{cb} | {a['n']}/{b['n']} |")
    if abl:
        lines += ["", "## Ablation (holdout)", "", "| variant | recall@5 | false refusal | deflection |", "|---|---:|---:|---:|"]
        for label, res in [("dense only (v1)", v1), ("hybrid, no rerank", abl), ("hybrid + rerank (v2)", v2)]:
            m = res["metrics"]
            lines.append(f"| {label} | {m['recall_at_5']['value']:.3f} | {m['false_refusal_rate']['value']:.3f} | "
                         f"{m['deflection_rate']['value']:.3f} |")
    if chaos:
        lines += ["", "## Failure simulation (offline stub model, n = 40)", "",
                  "| failure | fallback rate | answer rate | citation accuracy | tier leak |", "|---|---:|---:|---:|---:|"]
        for k, v in chaos["profiles"].items():
            lines.append(f"| {k} | {v['fallback_rate']['value']:.3f} | {v['answer_rate']['value']:.3f} | "
                         f"{v['citation_accuracy']['value']:.3f} | {v['tier_leak_rate']['value']:.3f} |")
    out = RES / "summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    v1, v2 = load("v1_holdout"), load("v2_holdout")
    if not v1 or not v2:
        raise SystemExit("run eval/run_eval.py for v1 and v2 first")
    abl = load("hybrid_no_rerank_holdout")
    chaos = load("chaos_suite")
    made = [kpi_chart(v1, v2), latency_chart(v2)]
    t = threshold_chart()
    if t:
        made.append(t)
    if chaos:
        made.append(chaos_chart(chaos))
    made.append(summary(v1, v2, abl, chaos))
    for m in made:
        print("wrote", m)


if __name__ == "__main__":
    main()
