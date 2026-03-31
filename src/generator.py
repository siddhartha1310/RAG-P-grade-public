import ollama
import re

def generate_answer_with_citations(query: str, context_chunks: list[dict]):
    """
    Consolidated RAG for 1B models:
    1. Direct Extraction (LLM)
    2. Python Grounding & Filtering
    """
    if not context_chunks:
        return "I don't know based on the provided documents."

    verified_facts = []
    seen_sentences = set()
    query_keywords = set(re.findall(r'\w+', query.lower())) - {'what', 'is', 'the', 'are', 'for', 'of', 'in', 'to', 'how', 'much', 'do', 'does', 'can', 'i'}

    for i, chunk in enumerate(context_chunks):
        # Pass 1: Extraction
        # We simplify the prompt to just ask for the answer
        prompt = f"""Context: {chunk['text']}
Question: {query}
Answer the question using ONLY the context provided.
Answer:"""
        
        try:
            response = ollama.chat(
                model='llama3.2:1b',
                messages=[{'role': 'user', 'content': prompt}]
            )
            ans = response['message']['content'].strip()
            
            if len(ans) < 5:
                continue

            # Pass 2: Python Verification
            sentences = re.split(r'(?<=[.!?])\s+', ans)
            
            # Extract metadata for richer citations
            metadata = chunk.get('metadata', {})
            source = metadata.get('source', 'Unknown Doc')
            page = metadata.get('page', '?')
            topic = metadata.get('topic', 'General')
            citation = f"[Doc: {source}, Page: {page}, Topic: {topic}]"
            
            for sent in sentences:
                sent_clean = sent.strip()
                if not sent_clean or sent_clean in seen_sentences:
                    continue
                
                # Basic cleaning for preamble removal
                sent_clean = re.sub(r"^(The context states that|According to the context,|The answer is)\s*", "", sent_clean, flags=re.IGNORECASE)
                
                words = set(re.findall(r'\w+', sent_clean.lower()))
                chunk_words = set(re.findall(r'\w+', chunk['text'].lower()))
                
                # 1. Grounding check (Must be in chunk)
                common_with_chunk = words.intersection(chunk_words) - {'the', 'is', 'a', 'and', 'to', 'of', 'in', 'on', 'at'}
                if len(common_with_chunk) < 2:
                    continue
                
                # 2. Question Relevance
                policy_context = {'policy', 'schedule', 'leave', 'days', 'requirement', 'accrue', 'limit', 'office', 'remote'}
                if not words.intersection(query_keywords | policy_context):
                    continue
                
                # 3. CONTRADICTION FILTER
                if any(phrase in sent_clean.lower() for phrase in ["not mentioned", "no mention", "does not mention", "doesn't mention", "is not provided", "not discussed"]):
                    continue

                verified_facts.append(f"{sent_clean} {citation}")
                seen_sentences.add(sent_clean)
                    
        except Exception as e:
            print(f"Error extracting from chunk {i}: {e}")

    if not verified_facts:
        return "I don't know based on the provided documents."

    # Return top 3 findings as a clean list
    return "\n".join([f"- {fact}" for fact in verified_facts[:3]])

if __name__ == "__main__":
    # Quick smoke test with mock context
    query = "How many days of paid leave can I take?"
    mock_context = [
        {
            "chunk_id": "chunk_0",
            "text": "The company provides 20 days of paid leave per year."
        },
        {
            "chunk_id": "chunk_1",
            "text": "Employees can work from home on Fridays."
        }
    ]
    
    print(f"\nGenerating answer for: '{query}'")
    answer = generate_answer_with_citations(query, mock_context)
    print(f"\nOllama Answer:\n{answer}")
