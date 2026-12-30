import os
import glob
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

def load_documents(directory_path: str = "data/documents/") -> List[Document]:
    """
    Finds all PDF files in the given directory and loads them.
    Returns a list of LangChain Document objects.
    """
    all_documents = []
    
    # Ensure directory path is correctly formatted
    if not os.path.exists(directory_path):
        print(f"Error: Directory '{directory_path}' does not exist.")
        return all_documents

    # 1. Find all PDF files
    search_pattern = os.path.join(directory_path, "*.pdf")
    pdf_files = glob.glob(search_pattern)
    
    if not pdf_files:
        print(f"Warning: No PDF files found in '{directory_path}'")
        return all_documents
    
    print(f"Found {len(pdf_files)} PDF file(s) in {directory_path}. Loading...")
    
    # 2. Load every PDF
    for file_path in pdf_files:
        try:
            loader = PyPDFLoader(file_path)
            # loader.load() returns a list of Document objects (one per page)
            docs = loader.load()
            all_documents.extend(docs)
            print(f" - Loaded {len(docs)} page(s) from {os.path.basename(file_path)}")
        except Exception as e:
            # Handle invalid PDF, empty PDF, or loading errors
            print(f" - Error loading {os.path.basename(file_path)}: {e}")
            
    return all_documents

def inspect_documents(documents: List[Document]):
    """
    Displays inspection details for a list of loaded Document objects.
    """
    if not documents:
        print("No documents to inspect.")
        return

    # Count unique PDF files by looking at the 'source' metadata
    unique_sources = set(doc.metadata.get("source", "Unknown") for doc in documents)
    
    print("\n" + "="*50)
    print("DOCUMENT INSPECTION")
    print("="*50)
    print(f"Total PDF files: {len(unique_sources)}")
    print(f"Total pages/documents loaded: {len(documents)}")
    print("="*50)
    
    for i, doc in enumerate(documents):
        # Extract metadata
        source_path = doc.metadata.get("source", "Unknown")
        filename = os.path.basename(source_path) if source_path != "Unknown" else "Unknown"
        
        # PyPDFLoader uses zero-based indexing for pages (e.g., page 0 is the first page).
        # We add 1 for user-friendly display without modifying the original metadata.
        page_num_zero_based = doc.metadata.get("page", 0)
        display_page = page_num_zero_based + 1
        
        content = doc.page_content
        char_count = len(content)
        
        # Display preview (first 300 characters)
        preview = content[:300].strip()
        if len(content) > 300:
            preview += "..."
            
        print(f"\nSource: {filename}")
        print(f"Page: {display_page}")
        print(f"Characters: {char_count}")
        print(f"\nText preview:\n{preview}")
        print("-" * 50)

if __name__ == "__main__":
    docs = load_documents("data/documents/")
    inspect_documents(docs)
