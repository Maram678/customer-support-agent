import json

from app.rag.ingest import ingest
from app.rag.vector_store import get_vector_store
from app.tools import create_ticket, get_customer_info, get_order_status, search_knowledge_base
from evaluation.run import evaluate_retrieval, retrieval_report, summarize


def test_lookups_ignore_case_and_report_missing_records():
    assert "Laptop" in get_order_status.invoke({"order_id": " ord001 "})
    assert "not found" in get_order_status.invoke({"order_id": "ORD999"})
    assert "Premium" in get_customer_info.invoke({"customer_id": "C001"})


def test_tickets_are_saved_with_increasing_ids():
    first = create_ticket.invoke({"customer_id": "C001", "issue": "Broken screen"})
    second = create_ticket.invoke({"customer_id": "C002", "issue": "Late parcel"})
    assert "T001" in first and "T002" in second


def test_ticket_needs_a_known_customer():
    result = create_ticket.invoke({"customer_id": "C999", "issue": "Help"})
    assert "No ticket was created" in result


def test_ingesting_twice_does_not_duplicate_chunks():
    _, chunks = ingest()
    ingest()
    assert len(get_vector_store().get()["ids"]) == chunks


def test_knowledge_base_returns_the_policy_and_a_clean_source():
    ingest()
    result = search_knowledge_base.invoke({"query": "warranty manufacturing defects"})
    assert result.startswith("Source: warranty_policy.txt")


def test_retrieval_metrics():
    ingest()
    cases = [{"question": "express shipping business days", "source": "shipping_policy.txt"}]
    assert evaluate_retrieval(get_vector_store(), cases) == {"hit@1": 1.0, "mrr": 1.0}


def test_summary_counts_misses_as_zero():
    ranked = [{"rank": 1}, {"rank": 2}, {"rank": None}, {"rank": 3}]
    summary = summarize(ranked, k=3)
    assert summary["hit@1"] == 0.25
    assert summary["hit@2"] == 0.5
    assert summary["hit@3"] == 0.75
    assert summary["mrr"] == (1 + 1 / 2 + 1 / 3) / 4


def test_retrieval_report_is_json_with_per_case_ranks():
    ingest()
    cases = [
        {"question": "express shipping business days", "source": "shipping_policy.txt"},
        {"question": "express shipping business days", "source": "not_indexed.txt"},
    ]
    report = json.loads(json.dumps(retrieval_report(get_vector_store(), cases, k=2)))
    assert report["cases"] == 2 and report["k"] == 2
    assert [case["rank"] for case in report["per_case"]] == [1, None]
    assert len(report["per_case"][0]["retrieved"]) == 2
    assert report["summary"]["hit@2"] == 0.5
