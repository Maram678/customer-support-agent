"""Access to the Chroma vector store."""

from functools import lru_cache

from langchain_chroma import Chroma

from app import config


@lru_cache
def get_embeddings():
    """Load the embedding model on first use, because it is slow to import."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)


@lru_cache
def get_vector_store():
    """Open the persisted collection."""
    return Chroma(
        persist_directory=str(config.CHROMA_PATH),
        embedding_function=get_embeddings(),
        collection_name=config.COLLECTION_NAME,
    )
