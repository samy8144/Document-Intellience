# Document Intelligence Chatbot 📚

A Multi-Format Document Intelligence Chatbot using RAG (Retrieval-Augmented Generation) with controlled Groq rephrasing logic to prevent hallucinations.

## Features

✅ **Multi-Format Support**: PDF, DOCX, TXT, HTML, PNG, JPG  
✅ **Local Unstructured Integration**: Uses locally cloned Unstructured.io repository  
✅ **Smart Document Parsing**: Intelligent text extraction and chunking  
✅ **FAISS Vector Database**: Fast semantic search with persistence  
✅ **Controlled AI Rephrasing**: Groq API with threshold-based decision logic  
✅ **No Hallucinations**: AI only rephrases retrieved content, never invents information  
✅ **Interactive UI**: Streamlit-based chat interface with source citations  

## Prerequisites

- Python 3.11+
- Groq API Key (get one at [console.groq.com](https://console.groq.com))
- Local Unstructured.io repository (already cloned at `../unstructured`)

## Installation

### 1. Navigate to the project directory

```bash
cd "c:\Users\samat\.gemini\antigravity\scratch\Document Intelligence\chatbot"
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install the local Unstructured library with extras

```bash
pip install -e "../unstructured[pdf,docx,image]"
```

This may take several minutes as it installs dependencies for PDF, DOCX, and image processing with OCR support.

### 4. Install project dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

```bash
copy .env.example .env
```

Edit `.env` and add your Groq API key:

```
GROQ_API_KEY=your_actual_groq_api_key_here
SIMILARITY_THRESHOLD=0.5
TOP_K_RESULTS=3
CHUNK_SIZE=500
```

## Usage

### Run the application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

### How to Use

1. **Upload Documents**: Click "Browse files" in the sidebar to select documents
2. **Process Documents**: Click "🚀 Process Documents" to extract and index content
3. **Ask Questions**: Type questions in the chat input box
4. **View Results**: See answers with similarity scores and source citations

### Understanding the Threshold Logic

The chatbot uses a **threshold-based decision rule** to prevent hallucinations:

- **Similarity Score ≥ Threshold (default 0.5)**: 
  - ✅ Groq API is called
  - Answer is a rephrasing of the retrieved content
  - Marked with 🤖 "Rephrased by Groq AI"

- **Similarity Score < Threshold**: 
  - ❌ Groq API is NOT called
  - Returns: "Answer not found in uploaded documents / Out of context"
  - Marked with ⚠️ "Out of Context"

### Adjusting Settings

Use the sidebar sliders to adjust:
- **Similarity Threshold**: Control when to use AI (0.0 - 1.0)
- **Top-K Results**: Number of chunks to retrieve (1 - 10)

## Project Structure

```
chatbot/
├── app.py                    # Streamlit UI application
├── config.py                 # Configuration and constants
├── ingestion.py              # Document parsing using local Unstructured
├── rag_pipeline.py           # RAG logic with FAISS and Groq
├── utils.py                  # Helper utilities
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variables template
├── .env                      # Your environment variables (create this)
└── data/
    ├── faiss_index/          # FAISS vector database storage
    └── uploads/              # Temporary uploaded files
```

## How It Works

### 1. Document Ingestion

- Uses **local Unstructured.io library** for parsing
- Supports partition functions for each file type:
  - `partition_pdf()` for PDFs
  - `partition_docx()` for DOCX files
  - `partition_text()` for TXT files
  - `partition_html()` for HTML files
  - `partition_image()` for PNG/JPG with OCR
- Smart chunking with `chunk_by_title()` strategy

### 2. Embedding & Indexing

- **SentenceTransformers** model: `all-MiniLM-L6-v2`
- **FAISS** vector database with cosine similarity
- Persistent index storage (survives app restarts)

### 3. RAG Pipeline

```
User Query → Embedding → FAISS Search → Similarity Check
                                            ↓
                        Score ≥ Threshold ──┴── Score < Threshold
                               ↓                       ↓
                          Groq Rephrasing      "Out of Context"
```

### 4. Groq System Prompt

```
You are a document-grounded assistant.
Rephrase the provided context into a clear, concise answer.
DO NOT add new information.
DO NOT infer beyond context.
If context is insufficient, respond: 'Out of context.'
```

## Supported File Formats

| Format | Extension | Processing Method |
|--------|-----------|-------------------|
| PDF | `.pdf` | Text extraction + OCR if needed |
| Word | `.docx` | Native structure parsing |
| Text | `.txt` | Direct text reading |
| HTML | `.html`, `.htm` | Structure-aware parsing |
| Images | `.png`, `.jpg`, `.jpeg` | OCR (Optical Character Recognition) |

## Troubleshooting

### Issue: ModuleNotFoundError for 'unstructured'

**Solution**: Ensure you installed the local Unstructured library:
```bash
pip install -e "../unstructured[pdf,docx,image]"
```

### Issue: "Groq API Key not configured" warning

**Solution**: 
1. Create `.env` file from `.env.example`
2. Add your Groq API key: `GROQ_API_KEY=your_key_here`
3. Restart the application

### Issue: "No content extracted from file"

**Solution**: 
- Ensure the file is not corrupted
- For images, ensure text is clear and readable for OCR
- Try other file formats

### Issue: Slow processing for large PDFs

**Solution**: 
- This is normal for PDFs with many pages
- The ingestion shows a progress bar
- Consider splitting very large documents

## Architecture

```mermaid
graph LR
    A[User Upload] --> B[Unstructured Parser]
    B --> C[Chunking Strategy]
    C --> D[SentenceTransformers]
    D --> E[FAISS Index]
    F[User Query] --> D
    D --> G[Similarity Search]
    G --> H{Score ≥ Threshold?}
    H -->|Yes| I[Groq API Rephrasing]
    H -->|No| J[Out of Context]
    I --> K[Display Answer]
    J --> K
```

## Technology Stack

- **Python 3.11+**
- **Streamlit**: Interactive web UI
- **Unstructured.io**: Document parsing and chunking
- **SentenceTransformers**: Text embeddings
- **FAISS**: Vector similarity search
- **Groq API**: LLM for controlled rephrasing
- **python-dotenv**: Environment configuration

## License

This project integrates with Unstructured.io, which is Apache 2.0 licensed.

## Credits

- **Unstructured.io**: Document parsing library
- **Groq**: Fast LLM inference
- **Meta AI**: FAISS vector search
- **Sentence-Transformers**: Embedding models
