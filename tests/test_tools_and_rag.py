from app.rag.ingest import ingest
from app.rag.vector_store import get_vector_store
from app.tools import create_ticket, get_customer_info, get_order_status, search_knowledge_base
from evaluation.run import evaluate_retrieval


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
