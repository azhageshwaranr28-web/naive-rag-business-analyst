import sys
import os

# Ensure we can import from src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.embeddings import create_embedding_model
from src.vector_store import create_vector_store, get_collection

class Retriever:
    """
    A simple retrieval class that connects the embedding model 
    and the ChromaDB persistent vector store.
    """
    def __init__(self, persist_dir="vectorstore", collection_name="business_documents"):
        print("Initializing Retriever...")
        
        # 1. Check if Vector Store exists
        if not os.path.exists(persist_dir):
            raise FileNotFoundError(f"Vector store directory '{persist_dir}' not found. Please run ingest.py first.")
            
        # 2. Load ChromaDB Client
        self.client = create_vector_store(persist_dir)
        if not self.client:
            raise RuntimeError("Failed to initialize ChromaDB persistent client.")
            
        # 3. Get Collection
        self.collection = get_collection(self.client, collection_name)
        if not self.collection:
            raise RuntimeError(f"Failed to load collection '{collection_name}'.")
            
        # 4. Initialize Embedding Model
        self.embedding_model = create_embedding_model()
        if not self.embedding_model:
            raise RuntimeError("Failed to load embedding model.")
            
    def retrieve_documents(self, query: str, k: int = 3):
        """
        Retrieves the top k most similar documents for the given query.
        """
        if not query or query.strip() == "":
            raise ValueError("Query cannot be empty.")
        if k <= 0:
            raise ValueError("k must be a positive integer greater than 0.")
            
        # Convert query to vector
        query_embedding = self.embedding_model.embed_query(query)
        
        # Perform similarity search in ChromaDB
        search_results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )
        
        return search_results, query_embedding

def display_results(search_results, k):
    # The results are nested in lists because we can pass multiple queries at once.
    # We only passed one query, so we look at index 0.
    docs = search_results["documents"][0]
    metas = search_results["metadatas"][0]
    dists = search_results["distances"][0]
    
    for i in range(min(k, len(docs))):
        print(f"Rank {i+1}")
        source = metas[i].get("source", "Unknown")
        # Display basename for cleaner output
        filename = os.path.basename(source) if source != "Unknown" else "Unknown"
        page = metas[i].get('page', 0)
        
        print(f"Source: {filename}")
        print(f"Page: {page}")
        # By default, ChromaDB calculates Euclidean (L2) distance or similar based on setup.
        # Lower distance means the vectors are closer together (more similar).
        print(f"Distance: {dists[i]:.4f}")
        print(f"Text:\n{docs[i]}\n")

def main():
    print("="*50)
    print("1. RETRIEVER INITIALIZATION")
    print("="*50)
    try:
        retriever = Retriever()
    except Exception as e:
        print(f"Initialization Error: {e}")
        return
        
    print(f"ChromaDB Collection count: {retriever.collection.count()}")

    print("\n" + "="*50)
    print("2. QUERY EMBEDDING INSPECTION")
    print("="*50)
    test_query = "What happened to ACME revenue?"
    try:
        results, q_emb = retriever.retrieve_documents(test_query, k=1)
        print(f"Query text: '{test_query}'")
        print(f"Embedding dimension: {len(q_emb)}")
        print(f"First 5 embedding values: {q_emb[:5]}")
    except Exception as e:
        print(f"Error during retrieval: {e}")
        return
    
    print("\n" + "="*50)
    print("3. TOP-K DEMONSTRATION")
    print("="*50)
    print("Retrieving results for the same query using different k values.")
    for k_val in [1, 2, 3]:
        print(f"\n--- Retrieving with k = {k_val} ---")
        res, _ = retriever.retrieve_documents(test_query, k=k_val)
        display_results(res, k_val)
        
    print("\n" + "="*50)
    print("4. TEST MULTIPLE QUESTIONS")
    print("="*50)
    questions = [
        "What happened to ACME revenue?",
        "What are the company's strategic priorities for 2027?",
        "How did the software services segment perform?",
        "What is the weather today?"
    ]
    
    for q in questions:
        print(f"\nQUESTION: '{q}'")
        print("-" * 40)
        res, _ = retriever.retrieve_documents(q, k=2)
        display_results(res, 2)
        
    print("\n(Note: The unrelated weather query still returned results because top-k retrieval ")
    print("always returns the nearest mathematically closest vectors, even if the absolute distance ")
    print("is large. We haven't implemented a relevance threshold yet!)")

if __name__ == "__main__":
    main()
