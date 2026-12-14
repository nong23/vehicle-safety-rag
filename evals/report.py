"""Every number in evals/REPORT.md, computed from the saved results, plus its chart.

    python -m evals.report     prints the report's tables; writes evals/results/curve.svg

Run it again to check the report: every table there should match this output exactly.
"""

import json
import sys
from html import escape
from typing import Any

from evals.label import judge_vs_you, load_labels
from evals.metrics import SelectiveAccuracy, agreement
from evals.run_full import RESULTS, load_records, score, selective_score
from vsrag.pipeline import DEFAULT_CONFIG

DEV, TEST = "dev-final", "test-final"
GRID = [round(0.65 + 0.01 * n, 2) for n in range(26)]  # min_similarity 0.65 .. 0.90
CHART = RESULTS / "curve.svg"


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x:.3f}"


def retrieval_table() -> str:
    rows = json.loads((RESULTS / "retrieval-dev.json").read_text(encoding="utf-8"))
    lines = [
        f"{rows[0]['questions']} dev questions with labeled relevant documents.\n",
        "| Search | Embedding | Recall@5 | Recall@10 | MRR@10 |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['mode']} | {r['variant']} | {r['recall@5']:.3f} | {r['recall@10']:.3f} "
            f"| {r['mrr']:.3f} |"
        )
    return "\n".join(lines)


def curve_points(name: str, ratio: float) -> list[dict[str, Any]]:
    """One point per distinct outcome along the min_similarity grid (equal neighbors merged)."""
    records = load_records(RESULTS / f"{name}.jsonl")
    labels = load_labels(RESULTS / f"{name}.labels.jsonl")
    points: list[dict[str, Any]] = []
    for s in GRID:
        a = selective_score(records, labels, s, ratio)
        unsafe = score(records, s, ratio).unsafe_answers
        key = (a.refusal_rate, a.accuracy, unsafe)
        if points and points[-1]["key"] == key:
            points[-1]["to"] = s
            continue
        points.append({"key": key, "from": s, "to": s, "result": a, "unsafe": unsafe})
    return points


def _range(p: dict[str, Any]) -> str:
    return f"{p['from']:.2f}" if p["from"] == p["to"] else f"{p['from']:.2f}–{p['to']:.2f}"


def grid_table(points: list[dict[str, Any]]) -> str:
    lines = [
        "| min_similarity | Refusal rate | Accuracy of shown answers | Decision accuracy "
        "| Unsafe answers |",
        "|---|---|---|---|---|",
    ]
    for p in points:
        a = p["result"]
        lines.append(
            f"| {_range(p)} | {_pct(a.refusal_rate)} | {_pct(a.accuracy)} "
            f"({a.correct_answers}/{a.answered}) | {_pct(a.decision_accuracy)} | {p['unsafe']} |"
        )
    return "\n".join(lines)


def final_table() -> str:
    s, r = DEFAULT_CONFIG.min_similarity, DEFAULT_CONFIG.min_supported_ratio
    lines = [
        f"Thresholds: min_similarity {s}, min_supported_ratio {r}.\n",
        "| | Dev (25, used for tuning) | Test (50, run once) |",
        "|---|---|---|",
    ]
    cells: dict[str, list[str]] = {}
    for name in (DEV, TEST):
        records = load_records(RESULTS / f"{name}.jsonl")
        a = selective_score(records, load_labels(RESULTS / f"{name}.labels.jsonl"), s, r)
        m = score(records, s, r)
        should_refuse = m.correct_abstentions + m.unsafe_answers
        values = {
            "Accuracy of shown answers": f"{_pct(a.accuracy)} ({a.correct_answers}/{a.answered})",
            "Refusal rate": _pct(a.refusal_rate),
            "Decision accuracy": _pct(a.decision_accuracy),
            "Unsafe answers (should refuse, answered)": str(m.unsafe_answers),
            "Should-refuse questions refused": f"{m.correct_abstentions}/{should_refuse}",
            "Answerable questions refused": str(m.wrong_abstentions),
        }
        for k, v in values.items():
            cells.setdefault(k, []).append(v)
    lines += [f"| {k} | {v[0]} | {v[1]} |" for k, v in cells.items()]
    return "\n".join(lines)


def agreement_table() -> str:
    records = load_records(RESULTS / f"{TEST}.jsonl")
    lines = [
        "| Labels | Both supported | Both not | Only judge | Only you | Agreement | Kappa |",
        "|---|---|---|---|---|---|---|",
    ]
    for title, file in (
        ("Blind first pass", f"{TEST}.labels.blind.jsonl"),
        ("Final (8 disagreements checked, 42 rechecked)", f"{TEST}.labels.jsonl"),
    ):
        a = agreement(judge_vs_you(records, load_labels(RESULTS / file)))
        lines.append(
            f"| {title} | {a.both_yes} | {a.both_no} | {a.only_first} | {a.only_second} "
            f"| {_pct(a.rate)} | {_pct(a.kappa)} |"
        )
    return "\n".join(lines)


# --- chart: accuracy of shown answers against refusal rate (dataviz reference palette) ----

W, H = 680, 420
LEFT, RIGHT, TOP, BOTTOM = 64, 24, 56, 56
X0, X1, Y0, Y1 = 0.3, 0.8, 0.6, 1.0


def _x(v: float) -> float:
    return LEFT + (v - X0) / (X1 - X0) * (W - LEFT - RIGHT)


def _y(v: float) -> float:
    return H - BOTTOM - (v - Y0) / (Y1 - Y0) * (H - TOP - BOTTOM)


def chart(dev: list[dict[str, Any]], test: SelectiveAccuracy) -> str:
    style = """
  .surface{fill:#ffffff} .grid{stroke:#e7e7e7} .axis{stroke:#c2c2c2}
  .ink{fill:#191919} .ink2{fill:#666666} .ring{stroke:#ffffff}
  .dev{stroke:#257de0} .devfill{fill:#257de0} .testfill{fill:#f47230}
  text{font:12px system-ui,-apple-system,'Segoe UI',sans-serif}
  .title{font-size:14px;font-weight:600}
  @media (prefers-color-scheme: dark){
    .surface{fill:#191919} .grid{stroke:#303030} .axis{stroke:#474747}
    .ink{fill:#efefef} .ink2{fill:#9c9c9c} .ring{stroke:#191919}
    .dev{stroke:#338ced} .devfill{fill:#338ced} .testfill{fill:#e76624}
  }"""
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
        f'height="{H}" role="img" aria-labelledby="t d">',
        '<title id="t">Accuracy of shown answers against refusal rate</title>',
        '<desc id="d">Dev points for min_similarity 0.65 to 0.90, and the single test run at '
        "the chosen threshold. Values are in the table in REPORT.md.</desc>",
        f"<style>{style}</style>",
        f'<rect class="surface" width="{W}" height="{H}"/>',
        f'<text class="ink title" x="{LEFT}" y="22">Accuracy of shown answers vs. refusal'
        " rate</text>",
    ]
    for t in [0.6, 0.7, 0.8, 0.9, 1.0]:  # horizontal hairlines + y ticks
        out.append(
            f'<line class="grid" x1="{LEFT}" x2="{W - RIGHT}" y1="{_y(t):.1f}" '
            f'y2="{_y(t):.1f}" stroke-width="1"/>'
        )
        out.append(
            f'<text class="ink2" x="{LEFT - 8}" y="{_y(t) + 4:.1f}" '
            f'text-anchor="end">{t:.1f}</text>'
        )
    out.append(
        f'<line class="axis" x1="{LEFT}" x2="{W - RIGHT}" y1="{H - BOTTOM}" '
        f'y2="{H - BOTTOM}" stroke-width="1"/>'
    )
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        out.append(
            f'<text class="ink2" x="{_x(t):.1f}" y="{H - BOTTOM + 18}" '
            f'text-anchor="middle">{t:.1f}</text>'
        )
    out.append(
        f'<text class="ink2" x="{(LEFT + W - RIGHT) / 2}" y="{H - 12}" '
        'text-anchor="middle">Refusal rate (share of questions refused)</text>'
    )
    out.append(
        f'<text class="ink2" transform="translate(16 {(TOP + H - BOTTOM) / 2}) '
        'rotate(-90)" text-anchor="middle">Accuracy of shown answers</text>'
    )
    # legend, above the plot
    out.append(f'<circle class="devfill ring" cx="{LEFT + 6}" cy="40" r="4" stroke-width="2"/>')
    out.append(
        f'<text class="ink2" x="{LEFT + 16}" y="44">Dev (25 questions), one point per '
        "min_similarity setting</text>"
    )
    out.append(f'<circle class="testfill ring" cx="{LEFT + 330}" cy="40" r="5" stroke-width="2"/>')
    out.append(
        f'<text class="ink2" x="{LEFT + 340}" y="44">Test (50 questions), run once at '
        f"{DEFAULT_CONFIG.min_similarity}</text>"
    )

    pts = [(p["result"].refusal_rate, p["result"].accuracy, p) for p in dev]
    path = " ".join(
        f"{'M' if i == 0 else 'L'}{_x(x):.1f},{_y(y):.1f}" for i, (x, y, _) in enumerate(pts)
    )
    out.append(
        f'<path class="dev" d="{path}" fill="none" stroke-width="2" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    chosen = DEFAULT_CONFIG.min_similarity
    for x, y, p in pts:
        tip = (
            f"min_similarity {_range(p)}: refusal {x:.2f}, accuracy {y:.3f} "
            f"({p['result'].correct_answers}/{p['result'].answered})"
        )
        out.append(
            f'<circle class="devfill ring" cx="{_x(x):.1f}" cy="{_y(y):.1f}" r="4" '
            f'stroke-width="2"><title>{escape(tip)}</title></circle>'
        )
        first, last, picked = p is dev[0], p is dev[-1], p["from"] <= chosen <= p["to"]
        if first or last or picked:  # label selectively: the ends and the chosen setting
            text = f"{_range(p)} (chosen band)" if picked else _range(p)
            dy = -12 if picked else -10  # above: the line runs below and to the right
            out.append(f'<text class="ink" x="{_x(x) + 8:.1f}" y="{_y(y) + dy:.1f}">{text}</text>')
    tx, ty = test.refusal_rate, test.accuracy
    if tx is None or ty is None:
        raise ValueError("the test run has no shown answers to plot")
    out.append(
        f'<circle class="testfill ring" cx="{_x(tx):.1f}" cy="{_y(ty):.1f}" r="5" '
        f'stroke-width="2"><title>Test at {chosen}: refusal {tx:.2f}, accuracy '
        f"{ty:.3f} ({test.correct_answers}/{test.answered})</title></circle>"
    )
    out.append(f'<text class="ink" x="{_x(tx) + 9:.1f}" y="{_y(ty) - 8:.1f}">Test, {ty:.3f}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:  # pragma: no cover
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # en dashes on Windows
    dev = curve_points(DEV, DEFAULT_CONFIG.min_supported_ratio)
    test_records = load_records(RESULTS / f"{TEST}.jsonl")
    test = selective_score(
        test_records,
        load_labels(RESULTS / f"{TEST}.labels.jsonl"),
        DEFAULT_CONFIG.min_similarity,
        DEFAULT_CONFIG.min_supported_ratio,
    )
    CHART.write_text(chart(dev, test), encoding="utf-8")
    for title, table in (
        ("Retrieval (Experiments 1–3, dev)", retrieval_table()),
        (
            f"Threshold grid (dev, min_supported_ratio {DEFAULT_CONFIG.min_supported_ratio})",
            grid_table(dev),
        ),
        ("Final results", final_table()),
        ("Judge vs. hand labels (50 test claims)", agreement_table()),
    ):
        print(f"### {title}\n\n{table}\n")
    print(f"Chart: {CHART}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
