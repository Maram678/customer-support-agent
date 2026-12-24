"""Policy search over the vector store."""

from langchain_core.tools import tool

from app import config
from app.rag.vector_store import get_vector_store


@tool
def search_knowledge_base(query: str) -> str:
    """Search company policies on refunds, returns, shipping and warranty."""
    documents = get_vector_store().similarity_search(query, k=config.RETRIEVAL_K)
    if not documents:
        return "No relevant information was found."
    return "\n\n---\n\n".join(
        f"Source: {doc.metadata.get('source', 'unknown')}\nContent: {doc.page_content}"
        for doc in documents
    )
