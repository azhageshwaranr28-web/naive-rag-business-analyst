import sys
import os
from typing import List

# Ensure we can import from src when running from root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.loader import load_documents

def split_documents(documents: List[Document], chunk_size: int = 800, chunk_overlap: int = 100) -> List[Document]:
    """
    Splits a list of LangChain Document objects into smaller chunks using
    RecursiveCharacterTextSplitter. Metadata is preserved.
    """
    if not documents:
        print("Error: Empty document list provided to split_documents.")
        return []
    
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        print("Error: Invalid chunk configuration. chunk_size must be > 0 and chunk_overlap must be < chunk_size.")
        return []

    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            # Default separators are used: ["\n\n", "\n", " ", ""]
        )
        
        # This function automatically preserves metadata!
        chunks = splitter.split_documents(documents)
        return chunks
    except Exception as e:
        print(f"Error during chunking: {e}")
        return []

def test_chunking():
    print("="*50)
    print("1. LOADING DOCUMENTS")
    print("="*50)
    # Load documents using the module from Milestone 2
    docs = load_documents("data/documents/")
    
    print("\n" + "="*50)
    print("2. CHUNKING DOCUMENTS")
    print("="*50)
    # We use initial values for experimentation: chunk_size=800, chunk_overlap=100
    chunks = split_documents(docs, chunk_size=800, chunk_overlap=100)
    
    if not chunks:
        print("No chunks were created.")
        return
        
    chunk_lengths = [len(c.page_content) for c in chunks]
    avg_len = sum(chunk_lengths) / len(chunk_lengths)
    min_len = min(chunk_lengths)
    max_len = max(chunk_lengths)
    
    print(f"Original document count: {len(docs)}")
    print(f"Total chunk count: {len(chunks)}")
    print(f"Average chunk length: {avg_len:.2f}")
    print(f"Minimum chunk length: {min_len}")
    print(f"Maximum chunk length: {max_len}")
    
    print("\n" + "="*50)
    print("3. CHUNK INSPECTION (SAMPLE)")
    print("="*50)
    for i, chunk in enumerate(chunks):
        if i >= 4:
            print("... (Skipping remaining chunks for brevity)")
            break
            
        source = chunk.metadata.get("source", "Unknown")
        filename = os.path.basename(source) if source != "Unknown" else "Unknown"
        display_page = chunk.metadata.get("page", 0) + 1
        
        preview = chunk.page_content[:300].replace('\n', ' ')
        if len(chunk.page_content) > 300:
            preview += "..."
            
        print(f"\n--- Chunk {i+1} ---")
        print(f"Source: {filename}")
        print(f"Page: {display_page}")
        print(f"Character count: {len(chunk.page_content)}")
        print(f"Chunk text preview:\n{preview}")
        
    print("\n" + "="*50)
    print("4. OVERLAP DEMONSTRATION TEST")
    print("="*50)
    # Because our annual_report.pdf pages are short (~450 characters), they won't 
    # trigger an 800-character split. Each page remains 1 chunk.
    # To demonstrate overlap without modifying production settings (chunk=800, overlap=100),
    # we create a synthetic long document (>1000 characters).
    
    long_text = (
        "Generative Artificial Intelligence refers to a class of AI systems capable of generating text, "
        "images, or other media in response to prompts. These models learn the patterns and structure of "
        "their input training data and then generate new data that has similar characteristics. "
        "In enterprise environments, Retrieval-Augmented Generation (RAG) has become incredibly popular. "
        "RAG attempts to solve the hallucination problem by grounding the model in factual data. "
        "Instead of just asking the LLM to generate an answer from its pre-training memory, a RAG system "
        "first performs a search against a database of internal company documents. "
        "The retrieved documents are then injected into the prompt as context. "
        "However, injecting a massive 100-page document into a prompt is computationally expensive "
        "and often exceeds the model's context window. This is exactly why we perform Text Chunking. "
        "By breaking large documents into smaller semantic chunks (e.g., 800 characters each), we can "
        "store them in a vector database and retrieve only the highly relevant snippets. "
        "To ensure we don't accidentally cut a crucial sentence in half right at the chunk boundary, "
        "we use 'chunk_overlap'. This means the end of Chunk 1 overlaps with the beginning of Chunk 2."
    )
    
    print(f"Created a long sample text of {len(long_text)} characters for demonstration.")
    demo_doc = Document(page_content=long_text, metadata={"source": "synthetic_demo.txt", "page": 0})
    
    demo_chunks = split_documents([demo_doc], chunk_size=800, chunk_overlap=100)
    
    print(f"Generated {len(demo_chunks)} chunks from the long text.")
    for i, c in enumerate(demo_chunks):
        print(f"\n--- Demo Chunk {i+1} ({len(c.page_content)} chars) ---")
        print(c.page_content)

if __name__ == "__main__":
    test_chunking()
