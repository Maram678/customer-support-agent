# Customer Support Agent

A tool-using support agent for an online store, built with LangGraph. It looks up customers and orders, creates support tickets, and answers policy questions from a knowledge base with retrieval-augmented generation (RAG). It runs as a FastAPI service or in the terminal.

## Problem

Many support questions are repetitive ("Where is my order?", "Can I return this?") but need live data or exact policy wording. A plain chatbot tends to guess. This agent chooses the right tool, answers from what the tool returned, and offers a ticket when it can't help.

## How it works

```mermaid
flowchart LR
    U[Customer message] --> L[LLM node]
    L -- tool calls --> T[Tool node]
    T -- results --> L
    L -- final answer --> R[Reply]
    T --- A[Customer lookup]
    T --- B[Order status]
    T --- C[Ticket creation<br/>SQLite]
    T --- D[Policy search<br/>ChromaDB]
```

| Part | Implementation |
|---|---|
| Orchestration | LangGraph `StateGraph` with a conditional model/tool loop |
| Model | Any OpenAI-compatible chat model with tool calling; Gemma through OpenRouter by default |
| Retrieval | ChromaDB with `BAAI/bge-small-en-v1.5` embeddings, 500-character chunks |
| Memory | Separate history for each session |
| Service | FastAPI, Docker |

### Design decisions

- **The model decides when to use a tool.** An early version set `tool_choice="required"`, which forced a tool call on every turn, so the agent looped and never answered.
- **Messages are appended, not replaced.** The state uses LangGraph's `add_messages` reducer. Without it, the model lost the customer's question after the first tool call.
- **The loop is bounded.** Each message has a step limit, and the agent ends with a clear reply instead of an error if it reaches it.
- **Tools check their input.** A ticket is only created for a customer who exists.
- **Indexing is repeatable.** Rebuilding the index replaces the old chunks, so it never adds duplicates.

## Getting started

Requires Python 3.10 or later and an [OpenRouter](https://openrouter.ai) API key.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then add your API key
python -m app.rag.ingest           # build the policy index
python -m app.cli                  # chat in the terminal
```

Try: *"What is the status of order ORD001?"*, *"What does the warranty cover?"* or *"I'm C002 and my headphones are broken. Please open a ticket."*

### API

```bash
uvicorn app.api:app
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the status of order ORD001?"}'
```

The response contains `session_id`, `reply` and `tools_used`. Send the `session_id` back to continue the conversation.

### Docker

```bash
docker build -t customer-support-agent .
docker run -p 8000:8000 --env-file .env customer-support-agent
```

## Tests and evaluation

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a scripted model and local embeddings, so they need no API key. They cover the agent loop, memory, tools, indexing and API.

Quality with the real models is measured separately, on a small labelled set in [`evaluation/cases.json`](evaluation/cases.json):

```bash
python -m evaluation.run retrieval   # hit@1 and mean reciprocal rank
python -m evaluation.run tools       # does the agent pick the right tool?
```

## Project structure

```
app/
├── agent.py        LangGraph graph and system prompt
├── api.py          FastAPI service
├── cli.py          Terminal chat
├── config.py       Settings
├── store.py        Sample records and ticket storage
├── rag/            Indexing and vector store
└── tools/          The four agent tools
data/
├── knowledge_base/ Policy documents
└── sample/         Fictional customers and orders
evaluation/         Labelled cases and metrics
tests/
```

## Limitations

- **No sign-in:** anyone who knows a customer or order ID can look it up. A real deployment must verify the customer and limit the tools to their own records.
- **Sample data:** customers, orders and policies are fictional.
- **Memory is temporary:** conversations are lost when the service restarts. LangGraph's SQLite or Postgres checkpointers would keep them.
- **Small knowledge base:** four short policy documents, so retrieval scores here say little about a larger collection.

## Next steps

- Customer authentication with per-customer access
- Hand-off to a human agent
- Persistent conversations and request tracing

## Licence

Released under the [MIT License](LICENSE).
