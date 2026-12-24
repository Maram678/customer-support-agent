import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from openai import OpenAIError

from app import api
from app.agent import build_graph
from tests.conftest import ScriptedModel


@pytest.fixture
def make_client(monkeypatch):
    def make(respond):
        graph = build_graph(ScriptedModel(respond=respond, seen=[]))
        monkeypatch.setattr(api, "build_graph", lambda: graph)
        return TestClient(api.app)

    return make


def test_chat_continues_a_session(make_client):
    with make_client(lambda m: AIMessage(content=str(len(m)))) as client:
        first = client.post("/chat", json={"message": "Hi"}).json()
        body = {"message": "Again", "session_id": first["session_id"]}
        assert first["reply"] == "2"
        assert client.post("/chat", json=body).json()["reply"] == "4"


def test_empty_message_is_rejected(make_client):
    with make_client(lambda m: AIMessage(content="x")) as client:
        assert client.post("/chat", json={"message": ""}).status_code == 422


def test_model_failure_returns_503(make_client):
    def fail(_):
        raise OpenAIError("down")

    with make_client(fail) as client:
        assert client.post("/chat", json={"message": "Hi"}).status_code == 503
