import os
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent

DOCS_PATH = Path(os.getenv("ZEPTO_POLICY_DOCS_PATH", BASE_DIR / "docs"))
CHROMA_PATH = Path(os.getenv("ZEPTO_CHROMA_PATH", BASE_DIR / "chroma_db"))
COLLECTION_NAME = os.getenv("ZEPTO_CHROMA_COLLECTION", "zepto_policies")

MODEL_NAME = "all-MiniLM-L6-v2"
POLICY_SOURCE_URL = "https://staticweb.zepto.com/terms-of-service/"
POLICY_SOURCE_VERSION = "1.5"
POLICY_SOURCE_LAST_UPDATED = "2026-08-20"

model = SentenceTransformer(MODEL_NAME)

client = chromadb.PersistentClient(path=str(CHROMA_PATH))

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def load_policy_documents():
    """Load non-empty .txt policy documents and fail on missing placeholders."""
    if not DOCS_PATH.exists():
        raise FileNotFoundError(f"Policy documents directory not found: {DOCS_PATH}")

    filenames = sorted(
        name for name in os.listdir(DOCS_PATH)
        if name.lower().endswith(".txt")
    )

    if not filenames:
        raise ValueError(
            f"No .txt policy documents found in {DOCS_PATH}. "
            "Add policy source documents before building the RAG index."
        )

    documents = []
    ids = []
    metadatas = []
    empty_files = []

    for filename in filenames:
        file_path = DOCS_PATH / filename
        text = file_path.read_text(encoding="utf-8").strip()

        if not text:
            empty_files.append(filename)
            continue

        documents.append(text)
        ids.append(Path(filename).stem)
        metadatas.append({
            "source": filename,
            "source_url": POLICY_SOURCE_URL,
            "source_version": POLICY_SOURCE_VERSION,
            "source_last_updated": POLICY_SOURCE_LAST_UPDATED,
        })

    if empty_files:
        raise ValueError(
            "Empty policy document(s) found: "
            + ", ".join(empty_files)
            + ". Populate or remove these placeholders before indexing."
        )

    return documents, ids, metadatas


def build_index():
    documents, ids, metadatas = load_policy_documents()

    vectors = model.encode(
        documents,
        normalize_embeddings=True,
        show_progress_bar=False
    ).tolist()

    # Rebuild the collection from the current corpus to avoid stale documents.
    existing = collection.get()
    if existing.get("ids"):
        collection.delete(ids=existing["ids"])

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=vectors,
        metadatas=metadatas
    )

    print(f"Indexed {len(ids)} documents.")
    print(f"Collection count: {collection.count()}")
    return len(ids)


def search(query, n_results=3):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query must be a non-empty string.")

    if not isinstance(n_results, int) or n_results < 1:
        raise ValueError("n_results must be a positive integer.")

    document_count = collection.count()
    if document_count == 0:
        raise RuntimeError(
            "The Zepto policy collection is empty. "
            "Run build_index() after populating support_assistant/docs."
        )

    query_embedding = model.encode(
        query.strip(),
        normalize_embeddings=True
    ).tolist()

    return collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, document_count)
    )


if __name__ == "__main__":
    build_index()

    test_query = "What extra charges may apply to a delivery?"
    results = search(test_query, n_results=3)

    print("Test query:", test_query)
    print("Retrieved IDs:", results["ids"][0])
    print("Top result:")
    print(results["documents"][0][0][:300])
