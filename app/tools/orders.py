"""Order tracking."""

from langchain_core.tools import tool

from app.store import find_record


@tool
def get_order_status(order_id: str) -> str:
    """Get the product, status and estimated delivery of an order using its ID, such as ORD001."""
    order = find_record("orders", order_id)
    if order is None:
        return f"Order {order_id} was not found."
    return (
        f"Order ID: {order_id.strip().upper()}\n"
        f"Product: {order['product']}\n"
        f"Status: {order['status']}\n"
        f"Estimated delivery: {order['estimated_delivery']}"
    )
