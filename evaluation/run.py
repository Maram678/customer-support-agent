"""Measure retrieval and tool selection.

python -m evaluation.run retrieval   # needs the vector store
python -m evaluation.run tools       # also needs an API key, and creates a real ticket
"""

import argparse
import json
import uuid
from pathlib import Path

CASES = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))


def evaluate_retrieval(store, cases, k=3):
    """Return hit@1 and mean reciprocal rank for the expected source file."""
    hits, reciprocal_ranks = 0, 0.0
    for case in cases:
        sources = [doc.metadata["source"] for doc in store.similarity_search(case["question"], k=k)]
        if case["source"] in sources:
            rank = sources.index(case["source"]) + 1
            hits += rank == 1
            reciprocal_ranks += 1 / rank
    return {"hit@1": hits / len(cases), "mrr": reciprocal_ranks / len(cases)}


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["retrieval", "tools"])
    if parser.parse_args().suite == "retrieval":
        from app.rag.vector_store import get_vector_store

        print(evaluate_retrieval(get_vector_store(), CASES["retrieval"]))
    else:
        from app.agent import build_graph

        print(evaluate_tools(build_graph(), CASES["tools"]))
