import os
import chromadb
from chromadb.config import Settings

def create_vector_store(persist_directory="vectorstore"):
    """
    Initializes a persistent ChromaDB client.
    The database will automatically create the directory if it doesn't exist.
    """
    try:
        client = chromadb.PersistentClient(path=persist_directory)
        return client
    except Exception as e:
        print(f"Error initializing ChromaDB: {e}")
        return None

def get_collection(client, collection_name="business_documents"):
    """
    Retrieves an existing collection or creates it if it doesn't exist.
    """
    try:
        return client.get_or_create_collection(name=collection_name)
    except Exception as e:
        print(f"Error accessing collection '{collection_name}': {e}")
        return None

def add_documents(collection, chunks, chunk_embeddings):
    """
    Adds document chunks and their embeddings to the Chroma collection.
    Uses 'upsert' to safely update existing records without creating duplicates.
    """
    if not chunks or not chunk_embeddings:
        print("Error: Empty chunks or embeddings list provided.")
        return

    ids = []
    documents = []
    metadatas = []
    embeddings = []
    
    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "Unknown")
        filename = os.path.basename(source)
        page = chunk.metadata.get("page", 0)
        
        # Create deterministic unique ID
        # e.g., "annual_report.pdf_page_1_chunk_0"
        chunk_id = f"{filename}_page_{page}_chunk_{i}"
        
        ids.append(chunk_id)
        documents.append(chunk.page_content)
        metadatas.append(chunk.metadata)
        embeddings.append(chunk_embeddings[i])
        
    try:
        # Upsert inserts new records, or updates them if the ID already exists.
        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings
        )
        print(f"Successfully upserted {len(ids)} chunks to the collection.")
    except Exception as e:
        print(f"Error adding documents to collection: {e}")
