# Document Intelligence

## Project Description and Purpose

**Document Intelligence** is a multi-format document chatbot that lets you upload documents (PDF, Word, text, HTML, images) and ask questions in natural language. It uses **RAG (Retrieval-Augmented Generation)** so answers are grounded in your uploaded content, with controlled **Groq** rephrasing and a similarity threshold to avoid hallucinations.

**Purpose:**

- Ingest and index multiple document formats in one place  
- Answer questions using only the content of your documents  
- Provide source citations and similarity scores for transparency  
- Keep AI answers under control: rephrase when relevant, “out of context” when not  

---

## Complete Tech Stack

| Layer | Technology |
|-------|------------|
| **Languages** | Python 3.11+ |
| **Web UI** | Streamlit |
| **Document parsing** | Unstructured.io (local install with PDF, DOCX, image extras) |
| **Embeddings** | SentenceTransformers (`all-MiniLM-L6-v2`) |
| **Vector DB** | FAISS (in-memory + persisted index) |
| **LLM / API** | Groq API (e.g. `llama-3.1-8b-instant`) |
| **Config** | python-dotenv, `.env` |
| **Other** | NumPy, Pandas, Pillow |

**APIs:**

- **Groq API** – used for rephrasing retrieved context when similarity is above threshold ([console.groq.com](https://console.groq.com))

**Databases / storage:**

- No external database; FAISS index and metadata stored under `chatbot/data/faiss_index/`.

---

## Step-by-Step Setup and Installation

### Prerequisites

- **Python 3.11+**
- **Groq API key** from [console.groq.com](https://console.groq.com)
- (Optional) Local **Unstructured** repo for full parsing – clone and use as below if you use it

### 1. Clone and go to the project

```bash
cd "Document Intelligence"
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\activate
```

**Windows (CMD):**

```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If you use a **local Unstructured** repo (e.g. for latest parsing/PDF-DOCX-image support), from the repo root run:

```bash
pip install -e "path/to/unstructured[pdf,docx,image]"
```

(Replace `path/to/unstructured` with the real path to your Unstructured clone.)

### 4. Configure environment variables

```bash
cd chatbot
copy .env.example .env
```

Edit `chatbot/.env` and set:

```env
GROQ_API_KEY=your_groq_api_key_here
SIMILARITY_THRESHOLD=0.5
TOP_K_RESULTS=3
CHUNK_SIZE=500
```

### 5. Run the application

**Windows (easiest):** run the batch file from the project root:

```cmd
chatbot\RUN_CHATBOT.bat
```

Or double-click `chatbot\RUN_CHATBOT.bat` in File Explorer. The app opens at **http://localhost:8501**.

**Alternative (any OS):** from the **chatbot** directory:

```bash
cd chatbot
streamlit run app.py
```

---

## Screenshots or Demo GIFs

Example screenshots of the running application:

### Main interface

![Main interface](screenshots/ui%20ss.bmp)

*Document upload sidebar and chat area.*

### Results / document Q&A

![Document Q&A results](screenshots/doc.bmp)

*Example question, answer with similarity score and source citation.*

---

## Project Structure

```
Document Intelligence/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── .gitignore
└── chatbot/
    ├── app.py                # Streamlit UI
    ├── config.py             # Config and constants
    ├── ingestion.py          # Document parsing (Unstructured)
    ├── rag_pipeline.py       # FAISS + Groq RAG
    ├── utils.py              # Helpers
    ├── .env.example          # Env template
    ├── .env                  # Your secrets (create from .env.example)
    ├── requirements.txt      # Same as root (optional duplicate)
    ├── data/
    │   ├── faiss_index/      # FAISS index + metadata
    │   └── uploads/          # Uploaded files
    └── RUN_CHATBOT.bat      # Windows launcher
```

---

## License and Credits

- **Unstructured.io** – document parsing (Apache 2.0)
- **Groq** – LLM API
- **FAISS (Meta)** – vector search
- **Sentence-Transformers** – embedding models
