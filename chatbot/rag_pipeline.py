"""
RAG Pipeline with FAISS vector database and Groq API integration.

This module implements embedding generation, FAISS indexing, similarity search,
and controlled Groq API integration with threshold-based decision logic.
"""

import pickle
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq

from config import (
    EMBEDDING_MODEL_NAME,
    GROQ_MODEL_NAME,
    GROQ_API_KEY,
    GROQ_SYSTEM_PROMPT,
    SIMILARITY_THRESHOLD,
    TOP_K_RESULTS,
    FAISS_INDEX_PATH,
    FAISS_METADATA_PATH,
)


class DocumentKnowledgeBase:
    """
    Knowledge base for document chunks using FAISS vector database.
    """
    
    def __init__(self, embedding_model_name: str = EMBEDDING_MODEL_NAME):
        """
        Initialize the knowledge base with embedding model.
        
        Args:
            embedding_model_name: Name of the SentenceTransformer model
        """
        # Store model name for lazy loading
        self.embedding_model_name = embedding_model_name
        self.embedding_model = None
        self.embedding_dim = 384  # Dimension for all-MiniLM-L6-v2
        
        # Initialize FAISS index
        self.index = None
        self.chunks = []  # Store chunk dictionaries with metadata
        self.embeddings = None
        
        # Initialize Groq client if API key is available
        self.groq_client = None
        if GROQ_API_KEY:
            self.groq_client = Groq(api_key=GROQ_API_KEY)
    
    def _ensure_model_loaded(self):
        """Lazy load the embedding model when first needed."""
        if self.embedding_model is None:
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
            self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            NumPy array of embeddings
        """
        self._ensure_model_loaded()
        embeddings = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True
        )
        return embeddings
    
    def add_documents(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Add document chunks to the knowledge base.
        
        Args:
            chunks: List of chunk dictionaries with 'text' and 'metadata' keys
        """
        if not chunks:
            raise ValueError("No chunks provided to add to knowledge base")
        
        # Extract texts
        texts = [chunk["text"] for chunk in chunks]
        
        # Generate embeddings
        new_embeddings = self.generate_embeddings(texts)
        
        # Initialize or update FAISS index
        if self.index is None:
            # Create new index
            self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product for cosine similarity
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(new_embeddings)
            self.index.add(new_embeddings)
            self.embeddings = new_embeddings
        else:
            # Add to existing index
            faiss.normalize_L2(new_embeddings)
            self.index.add(new_embeddings)
            self.embeddings = np.vstack([self.embeddings, new_embeddings])
        
        # Store chunks
        self.chunks.extend(chunks)
    
    def search(self, query: str, top_k: int = TOP_K_RESULTS) -> List[Dict[str, Any]]:
        """
        Search for similar chunks using FAISS.
        
        Args:
            query: Search query string
            top_k: Number of results to return
            
        Returns:
            List of dictionaries with 'text', 'score', and 'metadata'
        """
        if self.index is None or len(self.chunks) == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.generate_embeddings([query])
        faiss.normalize_L2(query_embedding)
        
        # Search
        top_k = min(top_k, len(self.chunks))  # Don't search for more than available
        distances, indices = self.index.search(query_embedding, top_k)
        
        # Format results
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.chunks):  # Safety check
                results.append({
                    "text": self.chunks[idx]["text"],
                    "score": float(distance),  # Cosine similarity score
                    "metadata": self.chunks[idx]["metadata"]
                })
        
        return results
    
    def query_with_rag(
        self,
        query: str,
        threshold: float = SIMILARITY_THRESHOLD,
        top_k: int = TOP_K_RESULTS
    ) -> Dict[str, Any]:
        """
        Query the knowledge base with RAG and controlled Groq rephrasing.
        
        This implements the critical decision logic:
        - If similarity score >= threshold: Call Groq to rephrase
        - If similarity score < threshold: Return "Out of context"
        
        Args:
            query: User's question
            threshold: Minimum similarity score to call Groq
            top_k: Number of chunks to retrieve
            
        Returns:
            Dictionary with answer, score, retrieved chunks, and metadata
        """
        # Search for relevant chunks
        results = self.search(query, top_k)
        
        if not results:
            return {
                "answer": "No documents have been uploaded yet. Please upload documents first.",
                "score": 0.0,
                "retrieved_chunks": [],
                "used_groq": False,
                "out_of_context": True
            }
        
        # Get top result
        top_result = results[0]
        top_score = top_result["score"]
        
        # CRITICAL DECISION LOGIC
        if top_score >= threshold:
            # Call Groq to rephrase the retrieved content
            if self.groq_client:
                try:
                    answer = self._rephrase_with_groq(query, top_result["text"])
                    return {
                        "answer": answer,
                        "score": top_score,
                        "retrieved_chunks": results,
                        "used_groq": True,
                        "out_of_context": False
                    }
                except Exception as e:
                    # Fallback if Groq fails
                    return {
                        "answer": f"Error calling Groq API: {str(e)}. Retrieved content: {top_result['text'][:500]}",
                        "score": top_score,
                        "retrieved_chunks": results,
                        "used_groq": False,
                        "out_of_context": False
                    }
            else:
                # No Groq API key, return retrieved content
                return {
                    "answer": f"⚠️ Groq API key not configured. Retrieved content:\n\n{top_result['text']}",
                    "score": top_score,
                    "retrieved_chunks": results,
                    "used_groq": False,
                    "out_of_context": False
                }
        else:
            # Below threshold - out of context
            return {
                "answer": "❌ Answer not found in uploaded documents / Out of context.",
                "score": top_score,
                "retrieved_chunks": results,
                "used_groq": False,
                "out_of_context": True
            }
    
    def _rephrase_with_groq(self, query: str, context: str) -> str:
        """
        Use Groq API to rephrase the retrieved context.
        
        Args:
            query: User's question
            context: Retrieved context to rephrase
            
        Returns:
            Rephrased answer from Groq
        """
        user_message = f"""Context:
{context}

Question: {query}

Answer:"""

        response = self.groq_client.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=[
                {"role": "system", "content": GROQ_SYSTEM_PROMPT},
                {"role": "user", "content": user_message}
            ],
            temperature=0.1,  # Low temperature for factual responses
            max_tokens=500
        )
        
        return response.choices[0].message.content
    
    def save_index(self, index_path: Optional[Path] = None, metadata_path: Optional[Path] = None) -> None:
        """
        Save FAISS index and metadata to disk.
        
        Args:
            index_path: Path to save FAISS index
            metadata_path: Path to save metadata
        """
        if self.index is None:
            raise ValueError("No index to save")
        
        index_path = index_path or FAISS_INDEX_PATH
        metadata_path = metadata_path or FAISS_METADATA_PATH
        
        # Save FAISS index
        faiss.write_index(self.index, str(index_path))
        
        # Save metadata (chunks and embeddings)
        metadata = {
            "chunks": self.chunks,
            "embeddings": self.embeddings
        }
        with open(metadata_path, "wb") as f:
            pickle.dump(metadata, f)
    
    def load_index(self, index_path: Optional[Path] = None, metadata_path: Optional[Path] = None) -> bool:
        """
        Load FAISS index and metadata from disk.
        
        Args:
            index_path: Path to FAISS index file
            metadata_path: Path to metadata file
            
        Returns:
            True if loaded successfully, False otherwise
        """
        index_path = index_path or FAISS_INDEX_PATH
        metadata_path = metadata_path or FAISS_METADATA_PATH
        
        if not index_path.exists() or not metadata_path.exists():
            return False
        
        try:
            # Load FAISS index
            self.index = faiss.read_index(str(index_path))
            
            # Load metadata
            with open(metadata_path, "rb") as f:
                metadata = pickle.load(f)
            
            self.chunks = metadata["chunks"]
            self.embeddings = metadata["embeddings"]
            
            return True
        except Exception:
            return False
    
    def clear(self) -> None:
        """
        Clear the knowledge base.
        """
        self.index = None
        self.chunks = []
        self.embeddings = None
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the knowledge base.
        
        Returns:
            Dictionary with statistics
        """
        return {
            "total_chunks": len(self.chunks),
            "embedding_dim": self.embedding_dim,
            "has_index": self.index is not None,
            "groq_configured": self.groq_client is not None,
        }
