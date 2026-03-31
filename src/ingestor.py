import os
import pypdf
import re

def load_document(file_path: str) -> list[dict]:
    """
    Reads .pdf and .txt files and returns a list of pages.
    Each page is a dict: {"text": str, "page_number": int, "source": str}
    """
    source_name = os.path.basename(file_path)
    pages = []
    
    if file_path.endswith(".pdf"):
        with open(file_path, "rb") as f:
            reader = pypdf.PdfReader(f)
            for i, page in enumerate(reader.pages):
                extracted = page.extract_text()
                if extracted:
                    pages.append({
                        "text": extracted,
                        "page_number": i + 1,
                        "source": source_name
                    })
    elif file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            # For TXT, we treat the whole thing as page 1
            pages.append({
                "text": f.read(),
                "page_number": 1,
                "source": source_name
            })
    else:
        raise ValueError("Only .pdf and .txt files supported")
    
    return pages

def chunk_document(pages: list[dict], chunk_size: int = 400, overlap: int = 100) -> list[dict]:
    """
    Splits a list of pages into a list of chunk dictionaries with metadata.
    """
    chunks = []
    chunk_idx = 0

    for page in pages:
        words = page["text"].split()
        start = 0
        
        while start < len(words):
            end = start + chunk_size
            chunk_text = " ".join(words[start:end])
            
            # Simple topic extraction: first 5-7 words or until first newline/punctuation
            first_line = chunk_text.split('\n')[0][:60]
            topic = re.sub(r'^[^\w]+', '', first_line).strip()
            if not topic: topic = "General Policy"

            chunks.append({
                "chunk_id": f"{page['source']}_p{page['page_number']}_c{chunk_idx}",
                "text": chunk_text,
                "metadata": {
                    "source": page["source"],
                    "page": page["page_number"],
                    "topic": topic
                }
            })
            chunk_idx += 1
            start += (chunk_size - overlap)

    return chunks

if __name__ == "__main__":
    os.makedirs("docs", exist_ok=True)
    sample_text = """
    # Section 1: Leave Policy
    All employees get 20 days paid leave per year.
    Leave must be submitted 3 days in advance.
    # Section 2: Remote Work
    Work From Home: Up to 2 days per week with manager approval by 9 AM.
    """
    with open("docs/sample_policy.txt", "w") as f:
        f.write(sample_text)

    pages = load_document("docs/sample_policy.txt")
    chunks = chunk_document(pages, chunk_size=20, overlap=5)
    print(f"Created {len(chunks)} chunks.")
    for chunk in chunks:
        print(f"\nID: {chunk['chunk_id']}")
        print(f"Source: {chunk['metadata']['source']} | Page: {chunk['metadata']['page']} | Topic: {chunk['metadata']['topic']}")
        print(f"Text: {chunk['text'][:50]}...")
