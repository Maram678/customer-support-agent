"""Support ticket creation."""

from langchain_core.tools import tool

from app.store import add_ticket, find_record


@tool
def create_ticket(customer_id: str, issue: str) -> str:
    """Create a support ticket for an issue the customer reported. Needs a valid customer ID."""
    if find_record("customers", customer_id) is None:
        return f"No ticket was created: customer {customer_id} was not found."
    if not issue.strip():
        return "No ticket was created: the issue description is empty."
    customer_id = customer_id.strip().upper()
    ticket_id = add_ticket(customer_id, issue.strip())
    return (
        "Support ticket created successfully.\n"
        f"Ticket ID: {ticket_id}\n"
        f"Customer ID: {customer_id}\n"
        f"Issue: {issue.strip()}\n"
        "Status: Open"
    )
