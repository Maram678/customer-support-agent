"""Settings read from environment variables or a local .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[1]
DOCUMENTS_PATH = BASE_DIR / "data" / "knowledge_base"
SAMPLE_DATA_PATH = BASE_DIR / "data" / "sample"
CHROMA_PATH = Path(os.getenv("CHROMA_PATH", BASE_DIR / "data" / "chroma_db"))
TICKETS_DB_PATH = Path(os.getenv("TICKETS_DB_PATH", BASE_DIR / "data" / "tickets.db"))

COLLECTION_NAME = "customer_support"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "3"))

LLM_MODEL = os.getenv("LLM_MODEL", "google/gemma-4-26b-a4b-it:free")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")

# Upper bound on graph steps for one user message (model and tool steps both count).
MAX_STEPS = int(os.getenv("MAX_STEPS", "12"))
