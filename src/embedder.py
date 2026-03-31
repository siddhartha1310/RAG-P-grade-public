import chromadb
from sentence_transformers import SentenceTransformer

# Initialize the embedding model (384-dimensional)
try:
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
except Exception:
    # Fallback in case first load requires download (shouldn't happen if already cached)
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Initialize ChromaDB persistent client
chroma_client = chromadb.PersistentClient(path="./chroma_db")

def create_collection(collection_name: str = "documents"):
    """Gets or creates a ChromaDB collection with cosine similarity."""
    return chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

def store_chunks(chunks: list[dict], collection_name: str = "documents"):
    """Encodes chunks into embeddings and stores them in ChromaDB."""
    collection = create_collection(collection_name)
    
    texts = [chunk["text"] for chunk in chunks]
    ids = [chunk["chunk_id"] for chunk in chunks]
    # Extract rich metadata
    metadatas = [c["metadata"] for c in chunks]
    
    print(f"Creating embeddings for {len(texts)} chunks...")
    embeddings = embedding_model.encode(texts, show_progress_bar=True).tolist()
    
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )
    print(f"Successfully stored {len(chunks)} chunks in ChromaDB (collection: {collection_name})")
    return collection

def get_embedding(text: str) -> list[float]:
    """Helper function to get an embedding for a single string."""
    return embedding_model.encode(text).tolist()

if __name__ == "__main__":
    # Quick manual test with sample data
    from ingestor import load_document, chunk_document
    import os
    
    if os.path.exists("docs/sample_policy.txt"):
        text = load_document("docs/sample_policy.txt")
        chunks = chunk_document(text, chunk_size=20, overlap=5)
        coll = store_chunks(chunks)
        print(f"Collection count: {coll.count()}")
    else:
        print("Sample file not found. Run ingestor.py first.")
