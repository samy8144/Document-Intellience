"""
Document Intelligence Chatbot - Working Version
Multi-Format RAG Chatbot with Controlled AI Rephrasing
"""
import streamlit as st
from pathlib import Path
import tempfile
from typing import List, Tuple

# Page config
st.set_page_config(
    page_title="Document Intelligence Chatbot",
    page_icon="📚",
    layout="wide"
)

# Import config and modules
try:
    from config import GROQ_API_KEY, SIMILARITY_THRESHOLD, TOP_K_RESULTS, CHUNK_SIZE
    from rag_pipeline import DocumentKnowledgeBase
    from ingestion import DocumentProcessor
except Exception as e:
    st.error(f"Import error: {e}")
    st.stop()

# Custom CSS
st.markdown("""
<style>
    .main-header {font-size: 2.5rem; font-weight: bold; color: #1f77b4; margin-bottom: 0.5rem;}
    .sub-header {font-size: 1.2rem; color: #666; margin-bottom: 2rem;}
    .chat-message {padding: 1rem; border-radius: 0.5rem; margin-bottom: 1rem;}
    .user-message {background-color: #e3f2fd;}
    .bot-message {background-color: #f5f5f5;}
    .similarity-high {color: #4caf50; font-weight: bold;}
    .similarity-medium {color: #ff9800; font-weight: bold;}
    .similarity-low {color: #f44336; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    if "kb" not in st.session_state:
        st.session_state.kb = DocumentKnowledgeBase()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "uploaded_files_info" not in st.session_state:
        st.session_state.uploaded_files_info = []
    if "processor" not in st.session_state:
        st.session_state.processor = DocumentProcessor()

init_session_state()

# Header
st.markdown('<div class="main-header">📚 Document Intelligence Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload documents and ask questions using RAG with controlled AI rephrasing</div>', unsafe_allow_html=True)

if not GROQ_API_KEY:
    st.warning("⚠️ **Groq API Key not configured!** Add your API key to `.env` file.")

# Sidebar
with st.sidebar:
    st.header("📁 Upload Documents")
    
    uploaded_files = st.file_uploader(
        "Choose files",
        type=['pdf', 'docx', 'txt', 'html', 'png', 'jpg', 'jpeg'],
        accept_multiple_files=True,
        help="Supports PDF, DOCX, TXT, HTML, and images"
    )
    
    # Process button
    if st.button("🚀 Process Documents", use_container_width=True, type="primary"):
        if not uploaded_files:
            st.warning("Please upload files first!")
        else:
            with st.spinner("Processing documents..."):
                temp_dir = Path(tempfile.gettempdir()) / "chatbot_uploads"
                temp_dir.mkdir(exist_ok=True)
                
                all_chunks = []
                processed_files = []
                
                for file in uploaded_files:
                    try:
                        # Save temp file
                        temp_path = temp_dir / file.name
                        temp_path.write_bytes(file.read())
                        
                        # Process
                        chunks = st.session_state.processor.process_document(str(temp_path))
                        all_chunks.extend(chunks)
                        processed_files.append(file.name)
                        
                    except Exception as e:
                        st.error(f"Error processing {file.name}: {e}")
                
                if all_chunks:
                    # Add to knowledge base
                    st.session_state.kb.add_documents(all_chunks)
                    st.session_state.uploaded_files_info = processed_files
                    st.success(f"✅ Processed {len(processed_files)} files, {len(all_chunks)} chunks!")
                    st.rerun()
    
    st.divider()
    
    # Knowledge base stats
    st.header("📊 Knowledge Base")
    try:
        stats = st.session_state.kb.get_stats()
        st.metric("Total Chunks", stats["total_chunks"])
        st.metric("Embedding Dim", stats["embedding_dim"])
        st.write(f"**Groq:** {'✅' if stats['groq_configured'] else '❌'}")
    except:
        st.info("No documents processed yet")
    
    # Uploaded files
    if st.session_state.uploaded_files_info:
        st.subheader("📄 Uploaded Files")
        for fname in st.session_state.uploaded_files_info:
            st.text(f"• {fname}")
    
    st.divider()
    
    # Settings
    st.header("⚙️ Settings")
    similarity_threshold = st.slider(
        "Similarity Threshold",
        0.0, 1.0, SIMILARITY_THRESHOLD,
        help="Minimum similarity to use Groq AI"
    )
    top_k = st.slider("Top-K Results", 1, 10, TOP_K_RESULTS)
    
    # Clear button
    if st.button("🗑️ Clear All", use_container_width=True):
        st.session_state.kb.clear()
        st.session_state.chat_history = []
        st.session_state.uploaded_files_info = []
        st.success("Cleared!")
        st.rerun()

# Main chat area
if st.session_state.kb.index is None or st.session_state.kb.get_stats()["total_chunks"] == 0:
    st.info("👋 Upload documents and click 'Process Documents' to get started!")
    
    with st.expander("📖 Quick Start Guide"):
        st.markdown("""
        ### How to Use
        1. **Upload** documents (sidebar) - supports PDF, DOCX, TXT, HTML, images
        2. **Process** - click '🚀 Process Documents'
        3. **Ask** questions in the chat below!
        4. **Review** answers with similarity scores and sources
        
        ### Features
        - 🔍 Smart parsing with local Unstructured.io
        - 🎯 FAISS vector search
        - 🤖 Groq AI rephrasing (llama3-70b-8192)
        - ⚡ Hallucination prevention via similarity threshold
        
        ### How It Works
        - **High similarity (≥ threshold)**: Groq rephrases context
        - **Low similarity (< threshold)**: "Out of context" response
        """)
else:
    # Display chat history
    for msg in st.session_state.chat_history:
        role = msg["role"]
        content = msg["content"]
        
        if role == "user":
            st.markdown(f'<div class="chat-message user-message">👤 **You:** {content}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-message bot-message">🤖 **Assistant:** {content}</div>', unsafe_allow_html=True)
            
            # Show metadata
            if "metadata" in msg:
                meta = msg["metadata"]
                score = meta.get("similarity_score", 0)
                
                # Color-coded score
                if score >= 0.7:
                    score_class = "similarity-high"
                elif score >= 0.5:
                    score_class = "similarity-medium"
                else:
                    score_class = "similarity-low"
                
                st.markdown(f'<p class="{score_class}">Similarity: {score:.3f}</p>', unsafe_allow_html=True)
                
                # Show context
                if "context" in meta and meta["context"]:
                    with st.expander("📄 View Retrieved Context"):
                        for i, ctx in enumerate(meta["context"][:3], 1):
                            st.markdown(f"**Chunk {i}:**\n{ctx}\n")
    
    # Chat input
    st.divider()
    user_question = st.chat_input("Ask a question about your documents...")
    
    if user_question:
        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        
        # Query knowledge base
        with st.spinner("Searching..."):
            result = st.session_state.kb.query(
                user_question,
                top_k=top_k,
                similarity_threshold=similarity_threshold
            )
        
        # Add assistant response
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": result["answer"],
            "metadata": {
                "similarity_score": result.get("similarity_score", 0),
                "context": result.get("context", [])
            }
        })
        
        st.rerun()
