import os
import streamlit as st

from src.loader import load_documents
from src.chunker import split_documents
from src.embeddings import create_embedding_model
from src.vector_store import create_vector_store, get_collection, add_documents
from src.rag import RAGPipeline

# 1. PAGE CONFIGURATION
st.set_page_config(page_title="AI Business Document Analyst", page_icon="📊", layout="wide")

# 10. SESSION STATE
if "processed_document" not in st.session_state:
    st.session_state.processed_document = False
if "processed_filename" not in st.session_state:
    st.session_state.processed_filename = None
if "document_stats" not in st.session_state:
    st.session_state.document_stats = {}
if "last_question" not in st.session_state:
    st.session_state.last_question = ""
if "last_answer" not in st.session_state:
    st.session_state.last_answer = ""
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []
if "last_retrieved_documents" not in st.session_state:
    st.session_state.last_retrieved_documents = []

# Cache RAG pipeline initialization so we don't reload models endlessly
@st.cache_resource
def get_rag_pipeline():
    return RAGPipeline()

# 2. SIDEBAR
with st.sidebar:
    st.title("AI Business Document Analyst")
    st.write("Upload a business document and ask questions using Naive RAG.")
    st.markdown("---")
    st.markdown("### System Information")
    st.write("**Embedding:** all-MiniLM-L6-v2")
    st.write("**Vector Database:** ChromaDB")
    st.write("**LLM:** Gemini 3.8 Flash")
    st.write("**RAG:** Naive RAG")

# MAIN AREA
st.title("📊 AI Business Document Analyst")

# 3. PDF UPLOAD
st.header("1. Upload Document")
uploaded_file = st.file_uploader("Upload a business document (PDF)", type=["pdf"])

if uploaded_file is not None:
    filename = uploaded_file.name
    file_size_kb = uploaded_file.size / 1024
    st.write(f"**Filename:** {filename}")
    st.write(f"**Size:** {file_size_kb:.2f} KB")

    # 4. DOCUMENT PROCESSING
    if st.button("Process Document"):
        with st.spinner("Processing document..."):
            try:
                # Ensure data/documents/ exists
                doc_dir = os.path.join("data", "documents")
                os.makedirs(doc_dir, exist_ok=True)
                
                # Save the uploaded file
                file_path = os.path.join(doc_dir, filename)
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Run Ingestion Pipeline
                st.info("Loading document...")
                # We specifically load just this file to prevent ingesting everything again
                # But our loader logic takes a directory. 
                # Let's use the loader. It will load everything in the directory.
                # To be precise, our loader logic loads the whole directory.
                docs = load_documents(doc_dir)
                
                st.info("Creating chunks...")
                chunks = split_documents(docs)
                
                st.info("Generating embeddings and updating vector database...")
                embedding_model = create_embedding_model()
                texts = [c.page_content for c in chunks]
                embeddings = embedding_model.embed_documents(texts)
                
                client = create_vector_store("vectorstore")
                collection = get_collection(client, "business_documents")
                add_documents(collection, chunks, embeddings)
                
                # Update Session State
                st.session_state.processed_document = True
                st.session_state.processed_filename = filename
                st.session_state.document_stats = {
                    "pages": len(docs),
                    "chunks": len(chunks)
                }
                
                st.success("Document processed successfully!")
            except Exception as e:
                st.error(f"Failed to process document: {e}")

if st.session_state.processed_document:
    st.success(f"Currently analyzing: **{st.session_state.processed_filename}**")
    st.write(f"Total Pages: {st.session_state.document_stats.get('pages', 0)} | Total Chunks: {st.session_state.document_stats.get('chunks', 0)}")
    
    st.markdown("---")
    
    # 5. QUESTION INPUT
    st.header("2. Ask a Question")
    question = st.text_input("Ask a question about your document:", placeholder="What happened to ACME revenue?")
    
    # 6. RAG EXECUTION
    if st.button("Ask Question"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Searching and generating answer..."):
                try:
                    rag = get_rag_pipeline()
                    result = rag.answer_question(question, k=3)
                    
                    st.session_state.last_question = question
                    st.session_state.last_answer = result["answer"]
                    st.session_state.last_sources = result["sources"]
                    st.session_state.last_retrieved_documents = result["retrieved_documents"]
                    
                except Exception as e:
                    st.error(f"Error generating answer: {e}")

    # 7. ANSWER DISPLAY
    if st.session_state.last_answer:
        st.subheader("Answer")
        st.write(st.session_state.last_answer)
        
        # 8. SOURCES
        st.subheader("Sources")
        if not st.session_state.last_sources:
            st.write("No sources found.")
        else:
            for i, src in enumerate(st.session_state.last_sources):
                # User-facing pages should be ONE-BASED
                display_page = src['page'] + 1
                st.write(f"📄 {src['source']} — Page {display_page}")
                
        # 9. RETRIEVED DOCUMENT DETAILS
        with st.expander("View Retrieved Context"):
            for i, doc in enumerate(st.session_state.last_retrieved_documents):
                display_page = doc['page'] + 1
                st.markdown(f"**Source:** {doc['source']} | **Page:** {display_page} | **Distance:** {doc['distance']:.4f}")
                st.text(doc['content'])
                st.markdown("---")
