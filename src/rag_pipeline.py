import os
import sys
from src.ingestor import load_document, chunk_document
from src.embedder import store_chunks, create_collection
from src.retriever import hybrid_search
from src.reranker import rerank_chunks
from src.generator import generate_answer_with_citations

# Configuration
COLLECTION_NAME = "acme_policy"
CHROMA_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")

def initialize_system(file_path: str):
    """
    Ingests and embeds a document to prepare the system for queries.
    """
    print(f"Initializing system with document: {file_path}")
    text = load_document(file_path)
    # Larger chunks to keep topics together (400 words)
    chunks = chunk_document(text, chunk_size=400, overlap=100)
    
    create_collection(COLLECTION_NAME)
    store_chunks(chunks, COLLECTION_NAME)
    print(f"Ingested {len(chunks)} chunks into {COLLECTION_NAME}.")
    return chunks

def run_query(query: str):
    """
    End-to-end RAG pipeline optimized for 1B models:
    Uses Top 2 best chunks to ensure full topic coverage while avoiding noise.
    """
    # 1. Hybrid Search (Vector + BM25)
    candidates = hybrid_search(query, COLLECTION_NAME, top_k=10)
    
    # 2. Re-ranking (Find the 2 best chunks)
    reranked = rerank_chunks(query, candidates, top_k=2)
    
    if not reranked:
        return "I don't know based on the provided documents."

    # 3. Generation from the top 2 sources
    answer = generate_answer_with_citations(query, reranked)
    
    return answer

if __name__ == "__main__":
    # Test run
    policy_file = "docs/comprehensive_policy.txt"
    if os.path.exists(policy_file):
        initialize_system(policy_file)
        
        test_query = "What is the hybrid work schedule?"
        print(f"\nQuery: {test_query}")
        print(f"Answer: {run_query(test_query)}")
    else:
        print(f"Error: {policy_file} not found.")
