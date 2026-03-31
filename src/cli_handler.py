import os
from src.rag_pipeline import run_query, COLLECTION_NAME
from src.ingestor import load_document, chunk_document
from src.embedder import store_chunks, create_collection

def handle_ingest(path: str):
    """Handles the /ingest command logic."""
    if not os.path.exists(path):
        return f"Error: Path '{path}' does not exist."

    files = []
    if os.path.isdir(path):
        for f in os.listdir(path):
            if f.endswith(('.txt', '.pdf')):
                files.append(os.path.join(path, f))
    elif path.endswith(('.txt', '.pdf')):
        files.append(path)

    if not files:
        return "No valid .txt or .pdf files found."

    results = []
    for f in files:
        try:
            text = load_document(f)
            chunks = chunk_document(text, chunk_size=400, overlap=100)
            create_collection(COLLECTION_NAME)
            store_chunks(chunks, COLLECTION_NAME)
            results.append(f"Successfully ingested: {os.path.basename(f)}")
        except Exception as e:
            results.append(f"Error processing {os.path.basename(f)}: {e}")
    
    return "\n".join(results)

def handle_query(question: str):
    """Handles the /query logic."""
    return run_query(question)

def get_help():
    """Returns the help text."""
    return """
Available Commands:
  /ingest [path]  - Ingest a file or directory of documents
  /query [text]   - Run a RAG query (or just type the question)
  /exit           - Close the application
"""
