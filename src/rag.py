import sys
import os

# Ensure we can import from src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm import create_llm
from src.retriever import Retriever

class RAGPipeline:
    def __init__(self):
        print("Initializing RAG Pipeline...")
        try:
            self.retriever = Retriever()
            self.llm = create_llm()
        except Exception as e:
            raise RuntimeError(f"Failed to initialize RAG Pipeline: {e}")

    def answer_question(self, query: str, k: int = 3):
        """
        Executes the full RAG pipeline:
        1. Validates question
        2. Retrieves top-k chunks
        3. Builds context
        4. Sends prompt to LLM
        5. Returns structured answer with generated citations
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")
            
        if k <= 0:
            raise ValueError("k must be a positive integer.")

        # 1. Retrieve chunks
        search_results, _ = self.retriever.retrieve_documents(query, k=k)
        
        docs = search_results["documents"][0]
        metas = search_results["metadatas"][0]
        dists = search_results["distances"][0]
        
        if not docs:
            return {
                "question": query,
                "answer": "No relevant documents found.",
                "sources": [],
                "retrieved_documents": []
            }
            
        # 2. Build Context and Citations (Python-side)
        context_text = ""
        unique_sources = []
        seen_sources = set()
        retrieved_documents = []
        
        for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
            # Source extraction
            source_file = os.path.basename(meta.get("source", "Unknown"))
            page = meta.get("page", 0)
            
            # Format context block clearly for the LLM
            context_text += f"\nSOURCE {i+1}:\nFile: {source_file}\nPage: {page}\n\nContent:\n{doc}\n"
            
            # Record for deduplicated sources list
            source_str = f"{source_file} — Page {page}"
            if source_str not in seen_sources:
                seen_sources.add(source_str)
                unique_sources.append({
                    "source": source_file,
                    "page": page
                })
                
            retrieved_documents.append({
                "source": source_file,
                "page": page,
                "content": doc,
                "distance": dist
            })

        # 3. Prompt Gemini
        prompt = f"""SYSTEM/INSTRUCTION:
Answer the user's question using ONLY the provided context.
If the context does not contain enough information to answer the question, clearly say that the information is not available in the provided documents.
Do not invent facts.
Do not use outside knowledge.

CONTEXT:
{context_text.strip()}

QUESTION:
{query}

ANSWER:
"""
        
        # 4. Generate Answer
        try:
            response = self.llm.invoke(prompt)
            answer = response.content.strip()
        except Exception as e:
            answer = f"Failed to generate answer due to LLM error: {e}"
            
        # 5. Return structured result
        return {
            "question": query,
            "answer": answer,
            "sources": unique_sources,
            "retrieved_documents": retrieved_documents
        }

def run_test(rag, question):
    print("\n" + "="*50)
    print(f"RAG TEST: '{question}'")
    print("="*50)
    
    try:
        result = rag.answer_question(question, k=3)
    except Exception as e:
        print(f"Error during testing: {e}")
        return
        
    # Context Inspection (for development)
    print("\n--- Context Inspection ---")
    print(f"Number of retrieved chunks: {len(result['retrieved_documents'])}")
    for i, doc in enumerate(result["retrieved_documents"]):
        print(f"- Chunk {i+1}: Source='{doc['source']}', Page={doc['page']}, Distance={doc['distance']:.4f}, Characters={len(doc['content'])}")
        
    # Final User-Facing Output
    print("\n--- Final Output ---")
    print("Question:")
    print(result["question"])
    
    print("\nAnswer:")
    print(result["answer"])
    
    print("\nSources:")
    if not result["sources"]:
        print("None")
    for i, src in enumerate(result["sources"]):
        print(f"{i+1}. {src['source']} — Page {src['page']}")

def main():
    print("="*50)
    print("INITIALIZATION")
    print("="*50)
    try:
        rag = RAGPipeline()
    except Exception as e:
        print(f"Failed to initialize RAG: {e}")
        return
        
    # Test 1 - Revenue
    run_test(rag, "What happened to ACME revenue?")
    
    # Test 2 - Software services
    run_test(rag, "How did the software services segment perform?")
    
    # Test 3 - 2027 Strategy
    run_test(rag, "What are ACME Corp's strategic priorities for 2027?")
    
    # Test 4 - Unknown Information (CEO favorite food)
    run_test(rag, "What is ACME Corp's CEO's favorite food?")
    
    # Test 5 - Unrelated (Capital of France)
    run_test(rag, "What is the capital of France?")

if __name__ == "__main__":
    main()
