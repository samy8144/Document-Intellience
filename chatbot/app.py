"""
Streamlit UI for Multi-Format Document Intelligence Chatbot.

This application provides an interactive interface for uploading documents
and chatting with them using RAG and controlled Groq rephrasing.
"""

import streamlit as st
from pathlib import Path
import time

from config import (
    SIMILARITY_THRESHOLD,
    TOP_K_RESULTS,
    CHUNK_SIZE,
    SUPPORTED_EXTENSIONS,
    GROQ_API_KEY,
)
from utils import validate_file_type, save_uploaded_file, format_metadata
from ingestion import batch_process_files
from rag_pipeline import DocumentKnowledgeBase


# Page configuration
st.set_page_config(
    page_title="Document Intelligence Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .stat-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .similarity-score {
        font-size: 0.9rem;
        color: #888;
        font-style: italic;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if "knowledge_base" not in st.session_state:
        st.session_state.knowledge_base = DocumentKnowledgeBase()
        st.session_state.index_loaded = False
    
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    if "uploaded_files_info" not in st.session_state:
        st.session_state.uploaded_files_info = []
    
    if "processing_complete" not in st.session_state:
        st.session_state.processing_complete = False


def display_header():
    """Display the application header."""
    st.markdown('<div class="main-header">📚 Document Intelligence Chatbot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Upload documents and ask questions using RAG with controlled AI rephrasing</div>',
        unsafe_allow_html=True
    )
    
    # API Key warning
    if not GROQ_API_KEY:
        st.warning("⚠️ **Groq API Key not configured!** Add your API key to `.env` file for AI-powered answers.")


def display_sidebar():
    """Display the sidebar with file upload and settings."""
    with st.sidebar:
        st.header("📁 Document Upload")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload Documents",
            type=list(SUPPORTED_EXTENSIONS.keys()),
            accept_multiple_files=True,
            help=f"Supported formats: {', '.join(SUPPORTED_EXTENSIONS.keys())}"
        )
        
        # Display uploaded files
        if uploaded_files:
            st.write(f"**{len(uploaded_files)} file(s) selected:**")
            for file in uploaded_files:
                file_type = validate_file_type(file.name)
                icon = "✅" if file_type else "❌"
                st.write(f"{icon} {file.name}")
            
            # Process button
            if st.button("🚀 Process Documents", type="primary", use_container_width=True):
                process_documents(uploaded_files)
        
        st.divider()
        
        # Settings
        st.header("⚙️ Settings")
        
        threshold = st.slider(
            "Similarity Threshold",
            min_value=0.0,
            max_value=1.0,
            value=SIMILARITY_THRESHOLD,
            step=0.05,
            help="Minimum similarity score to use Groq for rephrasing"
        )
        st.session_state.threshold = threshold
        
        top_k = st.slider(
            "Top-K Results",
            min_value=1,
            max_value=10,
            value=TOP_K_RESULTS,
            step=1,
            help="Number of chunks to retrieve"
        )
        st.session_state.top_k = top_k
        
        st.divider()
        
        # Knowledge base stats
        st.header("📊 Knowledge Base Stats")
        
        # Lazy load index if not already loaded
        if not st.session_state.get("index_loaded", False):
            try:
                if st.session_state.knowledge_base.load_index():
                    st.session_state.index_loaded = True
            except:
                pass  # Silently fail if index doesn't exist yet
        
        try:
            stats = st.session_state.knowledge_base.get_stats()
            st.metric("Total Chunks", stats["total_chunks"])
            st.metric("Embedding Dimension", stats["embedding_dim"])
            st.write(f"**Groq Configured:** {'✅' if stats['groq_configured'] else '❌'}")
        except Exception as e:
            st.info("Knowledge base initializing...")

        
        # Clear button
        if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
            st.session_state.knowledge_base.clear()
            st.session_state.chat_history = []
            st.session_state.uploaded_files_info = []
            st.session_state.processing_complete = False
            st.rerun()


def process_documents(uploaded_files):
    """Process uploaded documents and add to knowledge base."""
    with st.spinner("🔄 Processing documents..."):
        try:
            # Save uploaded files
            file_paths = []
            filenames = []
            
            for uploaded_file in uploaded_files:
                file_path = save_uploaded_file(uploaded_file)
                file_paths.append(file_path)
                filenames.append(uploaded_file.name)
            
            # Process files using the ingestion pipeline
            result = batch_process_files(file_paths, filenames, CHUNK_SIZE)
            
            chunks = result["chunks"]
            stats = result["stats"]
            
            if chunks:
                # Add to knowledge base
                st.session_state.knowledge_base.add_documents(chunks)
                
                # Save index for persistence
                st.session_state.knowledge_base.save_index()
                
                # Update session state
                st.session_state.uploaded_files_info.extend(filenames)
                st.session_state.processing_complete = True
                
                # Success message
                st.success(
                    f"✅ Successfully processed {stats['successful']}/{stats['total_files']} files! "
                    f"Created {stats['total_chunks']} chunks."
                )
                
                # Show errors if any
                if stats['errors']:
                    with st.expander("⚠️ Processing Errors"):
                        for error in stats['errors']:
                            st.error(error)
            else:
                st.error("❌ No content could be extracted from the uploaded files.")
        
        except Exception as e:
            st.error(f"❌ Error processing documents: {str(e)}")


def display_chat_interface():
    """Display the chat interface."""
    st.header("💬 Chat with Your Documents")
    
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            
            # Display metadata for assistant messages
            if message["role"] == "assistant" and "metadata" in message:
                metadata = message["metadata"]
                
                # Similarity score
                score = metadata.get("score", 0)
                score_color = "green" if score >= st.session_state.get("threshold", SIMILARITY_THRESHOLD) else "red"
                st.markdown(
                    f'<div class="similarity-score">Similarity Score: '
                    f'<span style="color: {score_color}; font-weight: bold;">{score:.3f}</span></div>',
                    unsafe_allow_html=True
                )
                
                # Retrieved chunks
                if metadata.get("retrieved_chunks"):
                    with st.expander("📄 Retrieved Context"):
                        for i, chunk in enumerate(metadata["retrieved_chunks"][:3], 1):
                            st.write(f"**Chunk {i}** (Score: {chunk['score']:.3f})")
                            st.write(chunk["text"][:300] + "..." if len(chunk["text"]) > 300 else chunk["text"])
                            st.write(f"*{format_metadata(chunk['metadata'])}*")
                            st.divider()
                
                # Display indicators
                col1, col2 = st.columns(2)
                with col1:
                    if metadata.get("used_groq"):
                        st.info("🤖 Rephrased by Groq AI")
                    elif metadata.get("out_of_context"):
                        st.warning("⚠️ Out of Context")
                with col2:
                    if not metadata.get("out_of_context") and metadata.get("retrieved_chunks"):
                        top_chunk = metadata["retrieved_chunks"][0]
                        source = top_chunk["metadata"].get("filename", "Unknown")
                        st.caption(f"📁 Source: {source}")
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message to chat history
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.write(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                # Query the knowledge base
                threshold = st.session_state.get("threshold", SIMILARITY_THRESHOLD)
                top_k = st.session_state.get("top_k", TOP_K_RESULTS)
                
                result = st.session_state.knowledge_base.query_with_rag(
                    query=prompt,
                    threshold=threshold,
                    top_k=top_k
                )
                
                answer = result["answer"]
                
                # Display answer
                st.write(answer)
                
                # Display metadata
                score = result.get("score", 0)
                score_color = "green" if score >= threshold else "red"
                st.markdown(
                    f'<div class="similarity-score">Similarity Score: '
                    f'<span style="color: {score_color}; font-weight: bold;">{score:.3f}</span></div>',
                    unsafe_allow_html=True
                )
                
                # Retrieved chunks
                if result.get("retrieved_chunks"):
                    with st.expander("📄 Retrieved Context"):
                        for i, chunk in enumerate(result["retrieved_chunks"][:3], 1):
                            st.write(f"**Chunk {i}** (Score: {chunk['score']:.3f})")
                            st.write(chunk["text"][:300] + "..." if len(chunk["text"]) > 300 else chunk["text"])
                            st.write(f"*{format_metadata(chunk['metadata'])}*")
                            st.divider()
                
                # Display indicators
                col1, col2 = st.columns(2)
                with col1:
                    if result.get("used_groq"):
                        st.info("🤖 Rephrased by Groq AI")
                    elif result.get("out_of_context"):
                        st.warning("⚠️ Out of Context")
                with col2:
                    if not result.get("out_of_context") and result.get("retrieved_chunks"):
                        top_chunk = result["retrieved_chunks"][0]
                        source = top_chunk["metadata"].get("filename", "Unknown")
                        st.caption(f"📁 Source: {source}")
                
                # Add to chat history
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "metadata": result
                })


def main():
    """Main application function."""
    initialize_session_state()
    display_header()
    display_sidebar()
    
    # Main content area
    if st.session_state.knowledge_base.get_stats()["total_chunks"] > 0:
        display_chat_interface()
    else:
        # Welcome message
        st.info(
            "👋 **Welcome!** Upload documents using the sidebar to get started. "
            "Supported formats: PDF, DOCX, TXT, HTML, PNG, JPG."
        )
        
        # Instructions
        with st.expander("📖 How to Use"):
            st.markdown("""
            ### Getting Started
            1. **Upload Documents**: Use the sidebar file uploader to select one or more documents
            2. **Process**: Click "🚀 Process Documents" to extract and index content
            3. **Ask Questions**: Type your questions in the chat input
            
            ### How It Works
            - **Document Parsing**: Uses Unstructured.io for intelligent document parsing
            - **Smart Search**: FAISS vector database finds relevant content
            - **Threshold Logic**: 
                - ✅ High similarity (≥ threshold): Groq AI rephrases the answer
                - ❌ Low similarity (< threshold): Returns "Out of context"
            - **No Hallucinations**: AI only rephrases retrieved content, never invents information
            
            ### Adjusting Settings
            - **Similarity Threshold**: Control when to use AI rephrasing (default: 0.5)
            - **Top-K Results**: Number of document chunks to retrieve (default: 3)
            """)


if __name__ == "__main__":
    main()
