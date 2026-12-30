import os
import sys
from dotenv import load_dotenv

# Ensure we can import from src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_google_genai import ChatGoogleGenerativeAI
from src.retriever import Retriever

# Load environment variables (like GEMINI_API_KEY) from .env file
load_dotenv()

def create_llm(model_name=None):
    """
    Initializes and returns the Gemini LLM via LangChain.
    Defaults to the model specified in the GEMINI_MODEL env var, or gemini-3.8-flash.
    """
    # The API key MUST be loaded from the environment, never hardcoded!
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY environment variable not found. "
            "Please create a .env file and add your GEMINI_API_KEY=your_key_here."
        )
    
    if not model_name:
        model_name = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
        
    try:
        # Initialize Gemini via LangChain
        # temperature=0 makes the model more deterministic and factual
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.0 
        )
        return llm
    except Exception as e:
        raise RuntimeError(f"Failed to initialize Gemini model: {e}")

def run_standalone_test(llm):
    print("\n" + "="*50)
    print("1. STANDALONE GEMINI TEST")
    print("="*50)
    
    question = "Explain what revenue means in simple terms."
    print(f"Model: {llm.model}")
    print(f"Question: '{question}'")
    
    try:
        response = llm.invoke(question)
        print(f"\nAnswer:\n{response.content}")
        print("\n(Standalone test successful! Gemini is responding independently.)")
    except Exception as e:
        print(f"Standalone test failed: {e}")

def create_rag_prompt(context, question):
    """
    Constructs the strict RAG prompt to ground the LLM on retrieved facts.
    """
    prompt = f"""SYSTEM/INSTRUCTION:
Answer the user's question using ONLY the provided context.
If the context does not contain enough information to answer the question, clearly say that the information is not available in the provided documents.
Do not invent facts.
Do not use outside knowledge.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
    return prompt

def run_rag_test(llm, retriever, question):
    print("\n" + "="*50)
    print(f"RAG TEST: '{question}'")
    print("="*50)
    
    # 1. Retrieve Context
    print("Retrieving context...")
    try:
        search_results, _ = retriever.retrieve_documents(question, k=2)
    except Exception as e:
        print(f"Retrieval failed: {e}")
        return
        
    docs = search_results["documents"][0]
    metas = search_results["metadatas"][0]
    
    if not docs:
        print("No documents retrieved.")
        return
        
    # 2. Inspect Context
    print("\n--- Context Inspection ---")
    print(f"Number of retrieved chunks: {len(docs)}")
    context_text = ""
    
    for i, (doc, meta) in enumerate(zip(docs, metas)):
        source = os.path.basename(meta.get("source", "Unknown"))
        page = meta.get("page", 0)
        char_count = len(doc)
        print(f"- Chunk {i+1}: Source='{source}', Page={page}, Characters={char_count}")
        
        # Build combined context string
        context_text += f"\n--- Source: {source} (Page {page}) ---\n{doc}\n"

    # 3. Build Prompt
    prompt = create_rag_prompt(context_text.strip(), question)
    
    # Print Prompt Inspection (only for the first test)
    if "What happened to ACME revenue?" in question:
        print("\n--- Prompt Inspection ---")
        # We print a truncated version so we don't dump huge text, but enough to see the structure
        print(prompt[:300] + "\n...\n[Context Text Truncated]\n...\n" + prompt[-60:])
        
    # 4. Generate Answer
    print("\n--- Final Answer Generation ---")
    print("Question:")
    print(question)
    
    print("\nRetrieved sources:")
    for meta in metas:
        print(f"{os.path.basename(meta.get('source', 'Unknown'))} — Page {meta.get('page', 0)}")
        
    print("\nAnswer:")
    try:
        response = llm.invoke(prompt)
        print(response.content)
    except Exception as e:
        print(f"Generation failed: {e}")

def main():
    print("="*50)
    print("INITIALIZATION")
    print("="*50)
    try:
        llm = create_llm()
        retriever = Retriever()
    except Exception as e:
        print(f"Setup Error: {e}")
        return
        
    # Test 1: Standalone
    run_standalone_test(llm)
    
    # Test 2: Grounded Question
    run_rag_test(llm, retriever, "What happened to ACME revenue?")
    
    # Test 3: Unknown Question (Hallucination Defense Test)
    run_rag_test(llm, retriever, "What was ACME Corp's CEO's favorite food?")
    
    # Test 4: Second Business Question
    run_rag_test(llm, retriever, "What are ACME Corp's strategic priorities for 2027?")

if __name__ == "__main__":
    main()
