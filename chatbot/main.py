"""
Document Intelligence Chatbot - Working Implementation
Built from working debug_app.py pattern
"""
import streamlit as st
from pathlib import Path
import tempfile

# Page config
st.set_page_config(page_title="Document Intelligence Chatbot", page_icon="📚", layout="wide")

# CSS
st.markdown("""
<style>
.main-header {font-size: 2.5rem; font-weight: bold; color: #1f77b4;}
.chat-msg {padding: 1rem; border-radius: 0.5rem; margin: 0.5rem 0;}
.user-msg {background-color: #e3f2fd;}
.bot-msg {background-color: #f5f5f5;}
.score-high {color: #4caf50; font-weight: bold;}
.score-med {color: #ff9800; font-weight: bold;}
.score-low {color: #f44336; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

# Lazy imports - only when needed
def get_config():
    """Lazy load config"""
    try:
        import config
        return config
    except Exception as e:
        st.error(f"Config error: {e}")
        return None

def get_knowledge_base():
    """Lazy load KB"""
    if "kb" not in st.session_state:
        from rag_pipeline import DocumentKnowledgeBase
        st.session_state.kb = DocumentKnowledgeBase()
    return st.session_state.kb

def get_processor():
    """Lazy load processor function"""
    from ingestion import process_uploaded_file
    return process_uploaded_file

# Initialize session
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "files_processed" not in st.session_state:
    st.session_state.files_processed = []

# Header
st.markdown('<div class="main-header">📚 Document Intelligence Chatbot</div>', unsafe_allow_html=True)
st.write("**Upload documents and ask questions using RAG with controlled AI rephrasing**")

# Get config
cfg = get_config()
if cfg and not cfg.GROQ_API_KEY:
    st.warning("⚠️ Groq API Key not configured!")

# Sidebar
with st.sidebar:
    st.header("📁 Upload Documents")
    
    files = st.file_uploader(
        "Choose files",
        type=['pdf', 'docx', 'txt', 'html', 'png', 'jpg'],
        accept_multiple_files=True
    )
    
    if st.button("🚀 Process Documents", use_container_width=True, type="primary"):
        if not files:
            st.warning("Upload files first!")
        else:
            # Create a placeholder for progress logs
            progress_box = st.empty()
            
            print(f"--- Processing {len(files)} files ---")
            
            kb = get_knowledge_base()
            print("Knowledge Base loaded.")
            
            process_file = get_processor()
            print("Processor loaded.")
            
            temp_dir = Path(tempfile.gettempdir()) / "chatbot_docs"
            temp_dir.mkdir(exist_ok=True)
            
            all_chunks = []
            for i, f in enumerate(files):
                try:
                    msg_1 = f"⏳ Processing {f.name} ({i+1}/{len(files)})... \n\n1. Saving file..."
                    progress_box.info(msg_1)
                    print(f"[{i+1}/{len(files)}] Saving {f.name}...")
                    
                    path = temp_dir / f.name
                    path.write_bytes(f.read())
                    
                    msg_2 = f"⏳ Processing {f.name} ({i+1}/{len(files)})... \n\n2. Parsing content (Strategy: Fast)..."
                    progress_box.info(msg_2)
                    print(f"[{i+1}/{len(files)}] Parsing {f.name}...")
                    
                    chunks = process_file(str(path), f.name)
                    print(f"[{i+1}/{len(files)}] Extracted {len(chunks)} chunks.")
                    
                    msg_3 = f"⏳ Processing {f.name} ({i+1}/{len(files)})... \n\n3. Extracted {len(chunks)} chunks..."
                    progress_box.info(msg_3)
                    
                    all_chunks.extend(chunks)
                    
                    if f.name not in st.session_state.files_processed:
                        st.session_state.files_processed.append(f.name)
                        
                except Exception as e:
                    err_msg = f"❌ Error with {f.name}: {str(e)}"
                    st.error(err_msg)
                    print(err_msg)
            
            if all_chunks:
                msg_embed = f"🧠 Generating Embeddings for {len(all_chunks)} chunks... (This may take a moment)"
                progress_box.info(msg_embed)
                print(f"Generating embeddings for {len(all_chunks)} chunks...")
                
                kb.add_documents(all_chunks)
                st.session_state.kb = kb  # Ensure state update
                print("Embeddings generated and added to KB.")
                
                progress_box.success(f"✅ Ready! Processed {len(files)} files, {len(all_chunks)} chunks.")
                st.rerun()
    
    st.divider()
    st.header("📊 Stats")
    
    try:
        kb = get_knowledge_base()
        stats = kb.get_stats()
        st.metric("Chunks", stats["total_chunks"])
        st.metric("Dimension", stats["embedding_dim"])
        st.write(f"**Groq:** {'✅' if stats['groq_configured'] else '❌'}")
    except:
        st.info("No documents yet")
    
    if st.session_state.files_processed:
        st.subheader("📄 Files")
        for fname in st.session_state.files_processed:
            st.text(f"• {fname}")
    
    st.divider()
    st.header("⚙️ Settings")
    
    threshold = st.slider("Similarity Threshold", 0.0, 1.0, cfg.SIMILARITY_THRESHOLD if cfg else 0.1)
    top_k = st.slider("Top-K Results", 1, 10, cfg.TOP_K_RESULTS if cfg else 3)
    
    if st.button("🗑️ Clear All"):
        kb = get_knowledge_base()
        kb.clear()
        st.session_state.chat_history = []
        st.session_state.files_processed = []
        st.rerun()

# Main area
try:
    kb = get_knowledge_base()
    has_docs = kb.index is not None and kb.get_stats()["total_chunks"] > 0
except:
    has_docs = False

if not has_docs:
    st.info("👋 Upload documents and click 'Process Documents' to start!")
    with st.expander("📖 Guide"):
        st.markdown("""
        ### How to Use
        1. Upload documents (PDF, DOCX, TXT, HTML, images)
        2. Click '🚀 Process Documents'
        3. Ask questions!
        
        ### Features
        - Smart parsing with Unstructured.io
        - FAISS vector search
        - Groq AI rephrasing (llama3-70b-8192)
        - Hallucination prevention
        """)
else:
    # Chat history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-msg user-msg">👤 **You:** {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-msg bot-msg">🤖 **Assistant:** {msg["content"]}</div>', unsafe_allow_html=True)
            
            if "meta" in msg:
                score = msg["meta"].get("score", 0)
                cls = "score-high" if score >= 0.3 else ("score-med" if score >= 0.15 else "score-low")
                st.markdown(f'<p class="{cls}">Similarity: {score:.3f}</p>', unsafe_allow_html=True)
                
                if "context" in msg["meta"]:
                    with st.expander("📄 Context"):
                        for i, ctx in enumerate(msg["meta"]["context"][:3], 1):
                            st.markdown(f"**Chunk {i}:** {ctx}\n")
    
    # Input
    st.divider()
    question = st.chat_input("Ask about your documents...")
    
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        
        with st.spinner("Searching..."):
            kb = get_knowledge_base()
            result = kb.query_with_rag(question, top_k=top_k, threshold=threshold)
        
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": result["answer"],
            "meta": {
                "score": result.get("score", 0),
                "context": [c["text"] for c in result.get("retrieved_chunks", [])],
                "used_groq": result.get("used_groq", False)
            }
        })
        st.rerun()
        st.rerun()
