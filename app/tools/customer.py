"""Customer lookup."""

from langchain_core.tools import tool

from app.store import find_record


@tool
def get_customer_info(customer_id: str) -> str:
    """Get a customer's name, email and membership using their customer ID, such as C001."""
    customer = find_record("customers", customer_id)
    if customer is None:
        return f"Customer {customer_id} was not found."
    return (
        f"Name: {customer['name']}\n"
        f"Email: {customer['email']}\n"
        f"Membership: {customer['membership']}"
    )
