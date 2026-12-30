import sys
import os
import time
import numpy as np

# Ensure we can import from src when running from root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_huggingface import HuggingFaceEmbeddings
from src.loader import load_documents
from src.chunker import split_documents

def create_embedding_model(model_name: str = "all-MiniLM-L6-v2"):
    """
    Creates and returns a HuggingFaceEmbeddings model instance.
    Downloads the model if it's not already cached.
    """
    try:
        # Load the model
        start_time = time.time()
        print(f"Loading embedding model '{model_name}'...")
        print("(Note: If this is the first execution, it may download the model from Hugging Face.)")
        
        # HuggingFaceEmbeddings defaults to using sentence-transformers
        embeddings = HuggingFaceEmbeddings(model_name=model_name)
        
        load_time = time.time() - start_time
        print(f"Model loaded successfully in {load_time:.2f} seconds.")
        return embeddings
    except ImportError as e:
        print(f"Error: Required package missing. {e}")
        return None
    except Exception as e:
        print(f"Error loading embedding model: {e}")
        return None

def cosine_similarity(vec1, vec2):
    """
    Minimal NumPy implementation of cosine similarity.
    Measures the cosine of the angle between two vectors.
    """
    v1 = np.array(vec1)
    v2 = np.array(vec2)
    
    # Cosine Similarity = (A . B) / (||A|| * ||B||)
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

def test_embeddings():
    print("="*50)
    print("1. MODEL INITIALIZATION")
    print("="*50)
    embedding_model = create_embedding_model()
    if not embedding_model:
        return

    print("\n" + "="*50)
    print("2. FIRST TEST - SINGLE TEXT")
    print("="*50)
    test_text = "The company's revenue increased by 20 percent."
    
    start_time = time.time()
    vector = embedding_model.embed_query(test_text)
    embed_time = time.time() - start_time
    
    print(f"Text: {test_text}")
    print(f"Embedding type: {type(vector)}")
    print(f"Embedding dimension: {len(vector)}")
    print(f"First 10 values: {vector[:10]}")
    print(f"Time to embed single text: {embed_time:.4f} seconds.")

    print("\n" + "="*50)
    print("3. EMBEDDING DOCUMENT CHUNKS")
    print("="*50)
    docs = load_documents("data/documents/")
    chunks = split_documents(docs)
    
    if not chunks:
        print("No chunks to embed.")
        return
        
    print(f"Generating embeddings for {len(chunks)} chunks...")
    start_time = time.time()
    
    # Conceptually: we pass the page_content of each chunk into the embedding model
    texts = [chunk.page_content for chunk in chunks]
    chunk_embeddings = embedding_model.embed_documents(texts)
    
    embed_time = time.time() - start_time
    print(f"Embedded {len(chunks)} chunks in {embed_time:.2f} seconds.")
    
    print(f"\nNumber of chunks: {len(chunks)}")
    print(f"Embedding dimension: {len(chunk_embeddings[0])}")
    print(f"Number of embeddings: {len(chunk_embeddings)}")
    
    print("\n" + "="*50)
    print("4. CHUNK EMBEDDING INSPECTION")
    print("="*50)
    for i, (chunk, emb) in enumerate(zip(chunks, chunk_embeddings)):
        if i >= 3:
            print("... (Skipping remaining chunks for brevity)")
            break
        
        source = chunk.metadata.get("source", "Unknown")
        filename = os.path.basename(source) if source != "Unknown" else "Unknown"
        page = chunk.metadata.get("page", 0) + 1
        
        print(f"\n--- Chunk {i+1} ---")
        print(f"Source: {filename}")
        print(f"Page: {page}")
        print(f"Character count: {len(chunk.page_content)}")
        print(f"Embedding dimension: {len(emb)}")
        print(f"First 5 embedding values: {emb[:5]}")

    print("\n" + "="*50)
    print("5. SEMANTIC SIMILARITY DEMONSTRATION")
    print("="*50)
    
    sent_A = "ACME revenue increased significantly."
    sent_B = "The company's sales grew substantially."
    sent_C = "The weather is rainy today."
    
    emb_A = embedding_model.embed_query(sent_A)
    emb_B = embedding_model.embed_query(sent_B)
    emb_C = embedding_model.embed_query(sent_C)
    
    sim_AB = cosine_similarity(emb_A, emb_B)
    sim_AC = cosine_similarity(emb_A, emb_C)
    sim_BC = cosine_similarity(emb_B, emb_C)
    
    print(f"Sentence A: '{sent_A}'")
    print(f"Sentence B: '{sent_B}'")
    print(f"Sentence C: '{sent_C}'")
    print("\nCosine Similarities:")
    print(f"A <-> B: {sim_AB:.4f} (High similarity: semantically related)")
    print(f"A <-> C: {sim_AC:.4f} (Low similarity: unrelated)")
    print(f"B <-> C: {sim_BC:.4f} (Low similarity: unrelated)")

    print("\n" + "="*50)
    print("6. QUESTION SIMILARITY EXPERIMENT")
    print("="*50)
    
    question = "What happened to ACME revenue?"
    ans_1 = "ACME revenue increased significantly."
    ans_2 = "The company expanded its office building."
    ans_3 = "The weather is rainy today."
    
    emb_q = embedding_model.embed_query(question)
    
    print(f"Question: '{question}'\n")
    
    options = [ans_1, ans_2, ans_3]
    for i, opt in enumerate(options):
        emb_opt = embedding_model.embed_query(opt)
        sim = cosine_similarity(emb_q, emb_opt)
        print(f"Option {i+1}: '{opt}' -> Similarity: {sim:.4f}")
        
    print("\n(Notice how Option 1 has the highest similarity. This is the foundation of semantic retrieval!)")

if __name__ == "__main__":
    test_embeddings()
