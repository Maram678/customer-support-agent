"""Shared fixtures. No test needs a network connection or an API key."""

import hashlib
import re

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult

from app import config
from app.rag import vector_store


class ScriptedModel(BaseChatModel):
    """A chat model that calls a function to decide each response."""

    respond: object
    seen: list = []
    bind_options: dict = {}

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.bind_options = kwargs
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.respond(messages))])


class WordEmbeddings(Embeddings):
    """Deterministic bag-of-words vectors, enough to test the retrieval plumbing."""

    def embed_query(self, text):
        vector = [0.01] * 512
        for word in re.findall(r"[a-z]{4,}", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 512] += 1.0
        return vector

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    """Give every test its own ticket database and vector store."""
    monkeypatch.setattr(config, "TICKETS_DB_PATH", tmp_path / "tickets.db")
    monkeypatch.setattr(config, "CHROMA_PATH", tmp_path / "chroma")
    monkeypatch.setattr(vector_store, "get_embeddings", WordEmbeddings)
    vector_store.get_vector_store.cache_clear()
    yield
    vector_store.get_vector_store.cache_clear()
