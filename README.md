# Customer Support Agent

A tool-using support agent for an online store, built with LangGraph. It looks up customers and orders, creates support tickets, and answers policy questions from a knowledge base with retrieval-augmented generation (RAG). It runs as a FastAPI service or in the terminal.

**Measured so far:** policy retrieval found the right document first for all 8 labelled questions (hit@1 1.00, mean reciprocal rank 1.00) with the real `BAAI/bge-small-en-v1.5` embeddings and ChromaDB. The knowledge base has only four short documents, so this says little about a larger collection. The language-model side (tool selection, real conversations) has not been run, because it needs an OpenRouter API key. Details are in [Evaluation results](#evaluation-results).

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

Add `--output results/retrieval.json` to the retrieval command to also save the settings, the summary and the rank of the expected document for every question.

### Evaluation results

**Retrieval (run).** Measured on 27 December 2026 in a Kaggle CPU kernel (4 vCPU, Python 3.13, no GPU), from commit `8939f01`:

```bash
python -m app.rag.ingest
python -m evaluation.run retrieval --output results/retrieval.json
```

| Setting | Value |
|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5` |
| Indexed | 4 documents, 4 chunks |
| Questions | 8 (2 per policy) |
| `RETRIEVAL_K` | 3 |

| Metric | Score |
|---|---|
| hit@1 | 1.00 (8 of 8) |
| hit@2 | 1.00 |
| hit@3 | 1.00 |
| Mean reciprocal rank | 1.00 |

The expected policy was ranked first for every question. The chart shows how close each question was to its expected policy and to the nearest other policy. The smallest gap was for *"How long do I have to ask for my money back?"* (refund policy 0.38, return policy 0.51), which is expected because the two policies overlap.

![Bar chart of Chroma distances for the 8 retrieval questions. For every question the expected policy document is closer than the nearest other policy document; hit@1 and MRR are both 1.00.](assets/retrieval_distances.png)

These numbers are a sanity check, not a benchmark. With only four short documents (each fits in one chunk) and eight questions written alongside them, a perfect score is easy to reach and says little about a larger or messier collection. Nothing was tuned against these cases. The raw results are in [`results/retrieval.json`](results/retrieval.json) and the run details (packages, hardware, test and lint output) in [`results/run_info.json`](results/run_info.json). The chart is drawn by `python scripts/plot_results.py`.

**Tool selection and live conversations (not run).** `python -m evaluation.run tools`, the terminal chat and the API all need the language model, and no OpenRouter API key was available. There are no measured tool-selection scores, example conversations or example API replies yet. The 8 tool-selection cases in `evaluation/cases.json` are ready to run once a key is set.

**Default model check.** Without a key, the default model id `google/gemma-4-26b-a4b-it:free` was checked against OpenRouter's public model list (`GET https://openrouter.ai/api/v1/models`) on 27 December 2026. The id is listed, and its supported parameters include `tools` and `tool_choice`. This shows only that OpenRouter advertises tool calling for the model, not how well it uses the tools here. The record is in [`results/openrouter_model_check.json`](results/openrouter_model_check.json).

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
results/            Raw evaluation results
scripts/            Chart drawing
assets/             Charts for this README
tests/
```

## Limitations

- **No sign-in:** anyone who knows a customer or order ID can look it up. A real deployment must verify the customer and limit the tools to their own records.
- **Sample data:** customers, orders and policies are fictional.
- **Memory is temporary:** conversations are lost when the service restarts. LangGraph's SQLite or Postgres checkpointers would keep them.
- **Small knowledge base:** four short policy documents, so retrieval scores here say little about a larger collection.
- **Language model not evaluated:** tool selection and answer quality have not been measured, because no API key was available for the runs above.

## Next steps

- Run `python -m evaluation.run tools` with an API key and report tool-selection accuracy
- A larger policy collection and more retrieval questions, so the retrieval score means more
- Customer authentication with per-customer access
- Hand-off to a human agent
- Persistent conversations and request tracing

## Licence

Released under the [MIT License](LICENSE).
