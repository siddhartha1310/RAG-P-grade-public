from sentence_transformers import CrossEncoder
# No src prefix needed if running from root with src in path, 
# but consistent with retriever fix:

# Initialize the cross-encoder model
# ms-marco-MiniLM-L-6-v2 is a good balance of speed and accuracy
try:
    rerank_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', local_files_only=True)
except Exception:
    # Fallback to download if not cached
    rerank_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def rerank_chunks(query: str, chunks: list[dict], top_k: int = 5):
    """
    Re-rank a list of candidate chunks for a given query using a Cross-Encoder.
    """
    if not chunks:
        return []
        
    # Prepare pairs for the cross-encoder: (query, chunk_text)
    pairs = [[query, chunk["text"]] for chunk in chunks]
    
    # Predict relevance scores
    scores = rerank_model.predict(pairs)
    
    # Attach scores to chunks and sort
    for i, score in enumerate(scores):
        chunks[i]["rerank_score"] = float(score)
        print(f"DEBUG: Rerank Score for {chunks[i]['chunk_id']}: {score:.4f}")
        
    # Sort descending by score
    reranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
    
    return reranked[:top_k]

if __name__ == "__main__":
    # Quick smoke test
    test_query = "How many days of leave do I get?"
    test_chunks = [
        {"chunk_id": "c1", "text": "Remote work is permitted up to 2 days per week."},
        {"chunk_id": "c2", "text": "The company provides 20 days of paid leave per year."},
        {"chunk_id": "c3", "text": "Office hours are from 9 AM to 5 PM."}
    ]
    
    print(f"Query: {test_query}")
    print("\nInitial Chunks:")
    for c in test_chunks:
        print(f"- {c['chunk_id']}: {c['text']}")
        
    results = rerank_chunks(test_query, test_chunks)
    
    print("\nRe-ranked Chunks:")
    for r in results:
        print(f"- {r['chunk_id']} (Score: {r['rerank_score']:.4f}): {r['text']}")
