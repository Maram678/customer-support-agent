"""Draw the retrieval chart from results/retrieval.json: python scripts/plot_results.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    report = json.loads((ROOT / "results" / "retrieval.json").read_text(encoding="utf-8"))
    cases = report["per_case"]
    labels, expected, other = [], [], []
    for case in cases:
        retrieved = case["retrieved"]
        correct = [r["distance"] for r in retrieved if r["source"] == case["expected_source"]]
        wrong = [r["distance"] for r in retrieved if r["source"] != case["expected_source"]]
        labels.append(f"{case['question']}\n(expected {case['expected_source']}, rank {case['rank']})")
        expected.append(correct[0] if correct else float("nan"))
        other.append(min(wrong))

    fig, ax = plt.subplots(figsize=(9, 6.2))
    y = range(len(cases))
    ax.barh([i + 0.2 for i in y], expected, height=0.4, color="#2a6f97", label="Expected policy")
    ax.barh([i - 0.2 for i in y], other, height=0.4, color="#bbbbbb",
            label="Closest other policy")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Chroma distance to the question (lower is closer)")
    s = report["summary"]
    ax.set_title(
        f"Policy retrieval, {report['cases']} questions, {report['embedding_model']}\n"
        f"hit@1 = {s['hit@1']:.2f}, MRR = {s['mrr']:.2f} (knowledge base of 4 short documents)",
        fontsize=10,
    )
    ax.legend(loc="lower right", fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = ROOT / "assets" / "retrieval_distances.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
