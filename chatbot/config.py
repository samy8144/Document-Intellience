"""
Configuration module for the Document Intelligence Chatbot.

This module centralizes all configuration settings, API keys, and constants.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
UPLOADS_DIR = DATA_DIR / "uploads"

# Ensure directories exist
FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# API Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Model Configuration
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
GROQ_MODEL_NAME = "llama-3.1-8b-instant"

# RAG Configuration
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.05"))
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "3"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))

# Supported file types
SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
    ".html": "html",
    ".htm": "html",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
}

GROQ_SYSTEM_PROMPT = """You are a helpful assistant designed to answer questions based ONLY on the provided context.
- Answer the user's question clearly and concisely using the context.
- If the answer is NOT in the context, you MUST reply: "The document does not contain this information."
- DO NOT use outside knowledge.
- DO NOT say "Based on the context" - just give the answer."""

# FAISS Index paths
FAISS_INDEX_PATH = FAISS_INDEX_DIR / "document_index.faiss"
FAISS_METADATA_PATH = FAISS_INDEX_DIR / "metadata.pkl"
