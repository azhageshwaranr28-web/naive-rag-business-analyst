import sys
import os

# Ensure we can import from src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.loader import load_documents
from src.chunker import split_documents
from src.embeddings import create_embedding_model
from src.vector_store import create_vector_store, get_collection, add_documents

def main():
    print("="*50)
    print("1. INGESTION PIPELINE")
    print("="*50)
    
    # 1. Load
    docs = load_documents("data/documents/")
    
    # 2. Chunk
    chunks = split_documents(docs)
    if not chunks:
        print("No chunks to process.")
        return
        
    # 3. Embed
    print("Initializing embedding model...")
    embedding_model = create_embedding_model()
    texts = [c.page_content for c in chunks]
    embeddings = embedding_model.embed_documents(texts)
    
    # 4. Store
    print("Initializing ChromaDB persistent storage...")
    client = create_vector_store("vectorstore")
    collection = get_collection(client, "business_documents")
    
    print("Storing chunks in ChromaDB...")
    add_documents(collection, chunks, embeddings)
    
    print("\n" + "="*50)
    print("2. VERIFY STORAGE")
    print("="*50)
    count = collection.count()
    print(f"Collection: business_documents")
    print(f"Stored documents: {count}")
    
    print("\n" + "="*50)
    print("3. INSPECT STORED DATA (Sample)")
    print("="*50)
    
    results = collection.get(limit=1, include=["documents", "metadatas", "embeddings"])
    if results and results["ids"]:
        print(f"ID: {results['ids'][0]}")
        print(f"Source: {results['metadatas'][0].get('source')}")
        print(f"Page: {results['metadatas'][0].get('page')}")
        print(f"Character count: {len(results['documents'][0])}")
        print(f"Text preview: {results['documents'][0][:100]}...")
        print(f"Embedding dimension: {len(results['embeddings'][0])}")

    print("\n" + "="*50)
    print("4. BASIC SIMILARITY QUERY (Built-in ChromaDB)")
    print("="*50)
    
    query = "What happened to ACME revenue?"
    query_embedding = embedding_model.embed_query(query)
    
    # Query ChromaDB directly
    search_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=2,
        include=["documents", "metadatas", "distances"]
    )
    
    print(f"Query: '{query}'\n")
    for idx, (doc, meta, dist) in enumerate(zip(
        search_results["documents"][0], 
        search_results["metadatas"][0], 
        search_results["distances"][0]
    )):
        print(f"Result {idx+1}")
        print(f"Source: {meta.get('source')}")
        print(f"Page: {meta.get('page')}")
        # Note: ChromaDB defaults to L2 distance. Smaller distance = more similar!
        print(f"Distance/similarity value: {dist:.4f}")
        print(f"Text preview: {doc[:100]}...\n")
        
    print("\n" + "="*50)
    print("5. METADATA FILTER TEST")
    print("="*50)
    # PyPDFLoader stores the path as metadata source
    filter_path = os.path.join("data", "documents", "annual_report.pdf")
    filter_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=1,
        where={"source": "data/documents\\annual_report.pdf"},
        include=["metadatas"]
    )
    if filter_results["metadatas"] and filter_results["metadatas"][0]:
        filtered_meta = filter_results["metadatas"][0][0]
        print(f"Successfully filtered! Result source: {filtered_meta.get('source')}")

if __name__ == "__main__":
    main()
