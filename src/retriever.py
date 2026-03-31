import chromadb
import os
from src.embedder import get_embedding
from rank_bm25 import BM25Okapi
import re

def tokenize(text: str):
    """Simple tokenizer that lowers and removes non-alphanumeric chars."""
    return re.sub(r"[^\w\s]", "", text.lower()).split()

def bm25_search(query: str, collection_name: str = "documents", top_k: int = 5):
    """
    Perform a keyword-based search using BM25.
    """
    path = os.getenv("CHROMA_DB_PATH", "./chroma_db")
    client = chromadb.PersistentClient(path=path)
    
    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        print(f"Error: Collection '{collection_name}' not found.")
        return []
        
    # Get all documents from the collection to build the BM25 index
    # In a real large-scale system, this should be pre-computed or indexed differently.
    all_docs = collection.get(include=["documents", "metadatas"])
    
    if not all_docs["ids"]:
        return []
        
    corpus = all_docs["documents"]
    tokenized_corpus = [tokenize(doc) for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    
    # Search
    tokenized_query = tokenize(query)
    doc_scores = bm25.get_scores(tokenized_query)
    
    # Create a list of (score, index) pairs and sort by score descending
    score_idx_pairs = sorted(
        [(score, i) for i, score in enumerate(doc_scores)],
        key=lambda x: x[0],
        reverse=True
    )
    
    # We need to map the results back to our chunk format
    formatted_results = []
    for score, idx in score_idx_pairs[:top_k]:
        # Include all results as RRF only needs ranks
        formatted_results.append({
            "chunk_id": all_docs["ids"][idx],
            "text": all_docs["documents"][idx],
            "metadata": all_docs["metadatas"][idx],
            "score": float(score)
        })
        
    return formatted_results

def vector_search(query: str, collection_name: str = "documents", top_k: int = 5):
    """
    Perform a semantic search in ChromaDB.
    Returns the top_k most relevant chunks.
    """
    client = chromadb.PersistentClient(path="./chroma_db")
    
    # Check if collection exists
    try:
        collection = client.get_collection(name=collection_name)
    except Exception as e:
        print(f"Error: Collection '{collection_name}' not found.")
        return []
        
    # Generate query embedding
    query_embedding = get_embedding(query)
    
    # Query ChromaDB
    # Note: query_embeddings expect a list of embeddings
    results = collection.query(
        query_embeddings=[query_embedding.tolist() if hasattr(query_embedding, "tolist") else query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    
    # Format the results into a consistent list of dicts
    formatted_results = []
    if results["ids"]:
        for i in range(len(results["ids"][0])):
            formatted_results.append({
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": results["distances"][0][i]
            })
            
    return formatted_results

def reciprocal_rank_fusion(vector_results: list[dict], bm25_results: list[dict], k: int = 60):
    """
    Combines two ranked lists of results using Reciprocal Rank Fusion.
    """
    fused_scores = {}
    
    # Process vector results
    for rank, result in enumerate(vector_results):
        chunk_id = result["chunk_id"]
        if chunk_id not in fused_scores:
            fused_scores[chunk_id] = {"score": 0.0, "result": result}
        fused_scores[chunk_id]["score"] += 1.0 / (k + rank + 1)
        
    # Process BM25 results
    for rank, result in enumerate(bm25_results):
        chunk_id = result["chunk_id"]
        if chunk_id not in fused_scores:
            fused_scores[chunk_id] = {"score": 0.0, "result": result}
        fused_scores[chunk_id]["score"] += 1.0 / (k + rank + 1)
        
    # Sort by fused score
    reranked_results = sorted(fused_scores.values(), key=lambda x: x["score"], reverse=True)
    
    # Return formatted list
    final_results = []
    for item in reranked_results:
        res = item["result"].copy()
        res["score"] = item["score"]
        final_results.append(res)
        
    return final_results

def hybrid_search(query: str, collection_name: str = "documents", top_k: int = 5):
    """
    Perform a hybrid search combining vector and BM25 results.
    """
    # Fetch more than top_k to allow for better fusion
    v_results = vector_search(query, collection_name=collection_name, top_k=top_k*2)
    b_results = bm25_search(query, collection_name=collection_name, top_k=top_k*2)
    
    hybrid_results = reciprocal_rank_fusion(v_results, b_results)
    return hybrid_results[:top_k]

if __name__ == "__main__":
    # Quick smoke test (assuming Slice 02 data exists)
    collection_name = "test_collection_deep_verify"
    query = "What is the policy on leave?"
    
    print(f"\n[Vector Search] for: '{query}'")
    v_results = vector_search(query, collection_name=collection_name)
    for r in v_results:
        print(f"[{r['chunk_id']}] {r['text'][:50]}...")
        
    print(f"\n[BM25 Search] for: '{query}'")
    b_results = bm25_search(query, collection_name=collection_name)
    for r in b_results:
        print(f"[{r['chunk_id']}] {r['text'][:50]}...")
        
    print(f"\n[Hybrid Search] for: '{query}'")
    h_results = hybrid_search(query, collection_name=collection_name)
    for r in h_results:
        print(f"[{r['chunk_id']}] (RRF Score: {r['score']:.4f}) {r['text'][:50]}...")
