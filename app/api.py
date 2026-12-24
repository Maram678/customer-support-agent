"""HTTP API: uvicorn app.api:app"""

import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from openai import OpenAIError
from pydantic import BaseModel, Field

from app.agent import ask, build_graph

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    """One customer message. Omit session_id to start a new conversation."""

    message: str = Field(min_length=1, max_length=2000)
    session_id: uuid.UUID | None = None


class ChatResponse(BaseModel):
    """The agent's reply, and the tools it used."""

    session_id: uuid.UUID
    reply: str
    tools_used: list[str]


@asynccontextmanager
async def lifespan(app):
    """Build the agent once at start-up."""
    app.state.graph = build_graph()
    yield


app = FastAPI(title="Customer Support Agent", lifespan=lifespan)


@app.get("/health")
def health():
    """Report that the service is running."""
    return {"status": "ok"}


@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:
    """Answer a customer message, remembering earlier messages in the session."""
    session_id = request.session_id or uuid.uuid4()
    try:
        reply, tools_used = ask(app.state.graph, request.message, str(session_id))
    except OpenAIError as error:
        logger.exception("The language model request failed")
        raise HTTPException(503, "The language model is unavailable. Try again later.") from error
    return ChatResponse(session_id=session_id, reply=reply, tools_used=tools_used)
