"""Build the vector store from the policy documents: python -m app.rag.ingest"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config
from app.rag.vector_store import get_vector_store


def load_documents(folder):
    """Load every .txt file, keeping only the file name as its source."""
    return [
        Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name})
        for path in sorted(folder.glob("*.txt"))
    ]


def ingest():
    """Rebuild the collection from scratch, so repeated runs never add duplicates."""
    documents = load_documents(config.DOCUMENTS_PATH)
    if not documents:
        raise FileNotFoundError(f"No .txt files found in {config.DOCUMENTS_PATH}")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    store = get_vector_store()
    store.reset_collection()
    store.add_documents(chunks)
    return len(documents), len(chunks)


if __name__ == "__main__":
    print("Indexed {} documents as {} chunks.".format(*ingest()))
