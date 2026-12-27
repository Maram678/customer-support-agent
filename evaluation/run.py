"""Measure retrieval and tool selection.

python -m evaluation.run retrieval   # needs the vector store
python -m evaluation.run retrieval --output results/retrieval.json
python -m evaluation.run tools       # also needs an API key, and creates a real ticket
"""

import argparse
import json
import uuid
from pathlib import Path

CASES = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))


def rank_cases(store, cases, k=3):
    """Return, for each case, the retrieved sources and the rank of the expected one (or None)."""
    ranked = []
    for case in cases:
        results = store.similarity_search_with_score(case["question"], k=k)
        sources = [doc.metadata["source"] for doc, _ in results]
        rank = sources.index(case["source"]) + 1 if case["source"] in sources else None
        ranked.append(
            {
                "question": case["question"],
                "expected_source": case["source"],
                "rank": rank,
                "retrieved": [
                    {"source": doc.metadata["source"], "distance": float(score)}
                    for doc, score in results
                ],
            }
        )
    return ranked


def summarize(ranked, k):
    """hit@1, mean reciprocal rank and hit@n for n = 1..k, from the per-case ranks."""
    ranks = [case["rank"] for case in ranked]
    summary = {
        "hit@1": sum(rank == 1 for rank in ranks) / len(ranks),
        "mrr": sum(1 / rank for rank in ranks if rank) / len(ranks),
    }
    for n in range(1, k + 1):
        summary[f"hit@{n}"] = sum(rank is not None and rank <= n for rank in ranks) / len(ranks)
    return summary


def evaluate_retrieval(store, cases, k=3):
    """Return hit@1 and mean reciprocal rank for the expected source file."""
    summary = summarize(rank_cases(store, cases, k), k)
    return {"hit@1": summary["hit@1"], "mrr": summary["mrr"]}


def evaluate_tools(graph, cases):
    """Return the share of questions for which every expected tool, and no other, was used."""
    from app.agent import ask

    correct = 0
    for case in cases:
        _, used = ask(graph, case["question"], str(uuid.uuid4()))
        passed = set(used) == set(case["expected"])
        correct += passed
        print(f"{'PASS' if passed else 'FAIL'}  {case['question']}  used={used}")
    return {"tool_selection_accuracy": correct / len(cases)}


def retrieval_report(store, cases, k):
    """Everything needed to trace the retrieval scores: settings, summary and per-case ranks."""
    from app import config

    ranked = rank_cases(store, cases, k)
    return {
        "embedding_model": config.EMBEDDING_MODEL,
        "k": k,
        "cases": len(cases),
        "indexed_chunks": len(store.get()["ids"]),
        "summary": summarize(ranked, k),
        "per_case": ranked,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["retrieval", "tools"])
    parser.add_argument("--output", type=Path, help="also write the retrieval results as JSON")
    args = parser.parse_args()
    if args.suite == "retrieval":
        from app import config
        from app.rag.vector_store import get_vector_store

        store = get_vector_store()
        print(evaluate_retrieval(store, CASES["retrieval"], k=config.RETRIEVAL_K))
        if args.output:
            report = retrieval_report(store, CASES["retrieval"], config.RETRIEVAL_K)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"Wrote {args.output}")
    else:
        from app.agent import build_graph

        print(evaluate_tools(build_graph(), CASES["tools"]))
