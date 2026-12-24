from langchain_core.messages import AIMessage

from app.agent import STEP_LIMIT_REPLY, ask, build_graph
from tests.conftest import ScriptedModel


def call(name, call_id="1", **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def order_model():
    """Look up ORD001 once, then answer from the tool result."""

    def respond(messages):
        if messages[-1].type == "tool":
            return AIMessage(content=f"Here you go. {messages[-1].text}")
        return call("get_order_status", order_id="ORD001")

    return ScriptedModel(respond=respond, seen=[])


def test_agent_calls_a_tool_then_answers():
    reply, tools_used = ask(build_graph(order_model()), "Where is ORD001?", "s")
    assert "Shipped" in reply
    assert tools_used == ["get_order_status"]


def test_model_still_sees_the_question_after_a_tool_call():
    model = order_model()
    ask(build_graph(model), "Where is ORD001?", "s")
    assert [m.type for m in model.seen[1]] == ["system", "human", "ai", "tool"]


def test_model_is_not_forced_to_call_a_tool():
    model = ScriptedModel(respond=lambda _: AIMessage(content="Hello!"), seen=[])
    assert ask(build_graph(model), "Hi", "s") == ("Hello!", [])
    assert "tool_choice" not in model.bind_options


def test_runaway_tool_calls_end_with_a_reply():
    model = ScriptedModel(respond=lambda _: call("get_order_status", order_id="ORD001"), seen=[])
    graph = build_graph(model)
    assert ask(graph, "Loop", "s")[0] == STEP_LIMIT_REPLY
    assert len(model.seen) < 10


def test_sessions_keep_separate_histories():
    model = ScriptedModel(respond=lambda m: AIMessage(content=str(len(m))), seen=[])
    graph = build_graph(model)
    assert ask(graph, "one", "a")[0] == "2"
    assert ask(graph, "two", "a")[0] == "4"
    assert ask(graph, "one", "b")[0] == "2"
