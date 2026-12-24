"""Tools the agent can call."""

from app.tools.customer import get_customer_info
from app.tools.knowledge_base import search_knowledge_base
from app.tools.orders import get_order_status
from app.tools.tickets import create_ticket

TOOLS = [get_customer_info, get_order_status, create_ticket, search_knowledge_base]
