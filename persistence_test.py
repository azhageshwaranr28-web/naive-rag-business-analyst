import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.vector_store import create_vector_store, get_collection

def main():
    print("="*50)
    print("RESTART PERSISTENCE TEST")
    print("="*50)
    
    print("1. Creating/opening ChromaDB from 'vectorstore/'...")
    client = create_vector_store("vectorstore")
    
    print("2. Opening the 'business_documents' collection...")
    collection = get_collection(client, "business_documents")
    
    if not collection:
        print("Failed to load collection.")
        return
        
    count = collection.count()
    print(f"3. Verifying stored documents: {count}")
    
    if count > 0:
        print("\nSUCCESS: Persistence verified! Documents exist without re-ingesting.")
    else:
        print("\nFAIL: No documents found in persistence directory.")

if __name__ == "__main__":
    main()
