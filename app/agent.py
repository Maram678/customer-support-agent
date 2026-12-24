"""The LangGraph agent: a model node and a tool node that loop until the model answers."""

import os
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.managed import RemainingSteps
from langgraph.prebuilt import ToolNode

from app import config
from app.tools import TOOLS

SYSTEM_PROMPT = """You are a customer support assistant for an online store.

- Use the tools to look up customers, orders and policies. Never guess order details or policy terms.
- Base policy answers only on the knowledge base results. If they don't cover the question, say so \
and offer to create a ticket.
- Ask for the customer ID or order ID when you need one and it is missing.
- Create a ticket only when the customer asks for one or agrees to it.
- Answer in the customer's language, briefly and politely."""

STEP_LIMIT_REPLY = (
    "Sorry, I couldn't complete that request. Please try rephrasing it, "
    "or ask me to create a support ticket."
)


class AgentState(TypedDict):
    """Conversation state. add_messages appends to the history instead of replacing it."""

    messages: Annotated[list[AnyMessage], add_messages]
    remaining_steps: RemainingSteps


def create_llm():
    """Create the chat model from the environment settings."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add it.")
    return ChatOpenAI(
        model=config.LLM_MODEL,
        base_url=config.LLM_BASE_URL,
        api_key=api_key,
        temperature=0,
        timeout=60,
    )


def should_continue(state):
    """Run the requested tools, or finish when the model gave a plain answer."""
    return "tools" if state["messages"][-1].tool_calls else END


def build_graph(llm=None, tools=None):
    """Compile the agent. A model or tool list can be injected for testing."""
    tools = tools or TOOLS
    # The model decides whether a tool is needed. Forcing one on every turn
    # would stop it from ever writing a final answer.
    llm_with_tools = (llm or create_llm()).bind_tools(tools)

    def llm_node(state):
        response = llm_with_tools.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        if response.tool_calls and state["remaining_steps"] <= 2:
            response = AIMessage(content=STEP_LIMIT_REPLY)
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("llm", llm_node)
    builder.add_node(
        "tools", ToolNode(tools, handle_tool_errors="The tool failed. Tell the customer.")
    )
    builder.add_edge(START, "llm")
    builder.add_conditional_edges("llm", should_continue, ["tools", END])
    builder.add_edge("tools", "llm")
    return builder.compile(checkpointer=InMemorySaver())


def ask(graph, message, session_id):
    """Send one message. Returns (reply, names of the tools used for it)."""
    run_config = {"configurable": {"thread_id": session_id}, "recursion_limit": config.MAX_STEPS}
    result = graph.invoke({"messages": [HumanMessage(message)]}, run_config)
    tools_used = []
    for item in reversed(result["messages"]):
        if item.type == "human":
            break
        if item.type == "tool":
            tools_used.insert(0, item.name)
    return result["messages"][-1].text, tools_used
