"""
Document Intelligence Chatbot - Simplified Version
Optimized to avoid initialization hangs
"""
import streamlit as st
from pathlib import Path

# Simple page config
st.set_page_config(
    page_title="Document Intelligence Chatbot",
    page_icon="📚",
    layout="wide"
)

# Title
st.title("📚 Document Intelligence Chatbot")
st.write("**Upload documents and ask questions using RAG with controlled AI rephrasing**")

# Check for API key
try:
    from config import GROQ_API_KEY
    if not GROQ_API_KEY:
        st.warning("⚠️ Groq API Key not configured! Add your API key to `.env` file.")
except Exception as e:
    st.error(f"Error loading config: {e}")

# Lazy imports and initialization
@st.cache_resource
def load_knowledge_base():
    """Lazy load the knowledge base"""
    try:
        from rag_pipeline import DocumentKnowledgeBase
        kb = DocumentKnowledgeBase()
        return kb
    except Exception as e:
        st.error(f"Error loading knowledge base: {e}")
        return None

# Sidebar
with st.sidebar:
    st.header("📁 Document Upload")
    st.info("🚧 Upload feature loading...")
    
    if st.button("Initialize System"):
        with st.spinner("Loading components..."):
            kb = load_knowledge_base()
            if kb:
                st.success("✅ System ready!")
                st.session_state.kb = kb
            else:
                st.error("Failed to load system")

# Main area
if "kb" in st.session_state:
    st.success("✅ Knowledge Base Loaded")
    stats = st.session_state.kb.get_stats()
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Chunks", stats["total_chunks"])
    col2.metric("Embedding Dim", stats["embedding_dim"])
    col3.metric("Groq", "✅" if stats["groq_configured"] else "❌")
else:
    st.info("👋 Click 'Initialize System' in the sidebar to start")
    
    with st.expander("📖 Quick Start Guide"):
        st.markdown("""
        ### How to Use
        1. Click **Initialize System** in sidebar (first time only)
        2. Upload documents (PDF, DOCX, TXT, HTML, images)
        3. Process documents
        4. Ask questions!
        
        ### Features
        - 🔍 Smart document parsing with Unstructured.io
        - 🎯 FAISS vector search
        - 🤖 Groq AI rephrasing
        - ⚡ Hallucination prevention with threshold logic
        """)
