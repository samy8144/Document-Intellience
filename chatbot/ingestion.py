"""
Document Ingestion Pipeline using local Unstructured library.

This module handles document parsing and chunking using the local Unstructured.io
repository for all supported file formats.
"""

from typing import List, Dict, Any, Optional

# Robust imports to prevent crash on missing dependencies
try:
    from unstructured.partition.pdf import partition_pdf
except ImportError:
    partition_pdf = None

try:
    from unstructured.partition.docx import partition_docx
except ImportError:
    partition_docx = None

try:
    from unstructured.partition.text import partition_text
except ImportError:
    partition_text = None

try:
    from unstructured.partition.html import partition_html
except ImportError:
    partition_html = None

# Disabled to prevent hard crash on Windows
# try:
#     from unstructured.partition.image import partition_image
# except ImportError:
#     partition_image = None
partition_image = None

# try:
#     from unstructured.partition.auto import partition
# except ImportError:
#     partition = None
partition = None

from unstructured.chunking.title import chunk_by_title
from unstructured.documents.elements import Element

from config import CHUNK_SIZE
from utils import get_file_type


def parse_document(file_path: str, file_type: str) -> List[Element]:
    """
    Parse a document using the appropriate Unstructured partition function.
    
    Args:
        file_path: Path to the document file
        file_type: Type of document (pdf, docx, txt, html, image)
        
    Returns:
        List of Unstructured Element objects
    """
    try:
        if file_type == "pdf":
            if partition_pdf:
                # Use 'fast' strategy to extract text only (skips OCR/Images)
                # This prevents crashes if Poppler/Tesseract are missing
                try:
                    elements = partition_pdf(filename=file_path, strategy="fast")
                except:
                    # Fallback to default if fast fails
                    elements = partition_pdf(filename=file_path)
            else:
                raise ImportError("partition_pdf not available")
        elif file_type == "docx":
            if partition_docx:
                elements = partition_docx(filename=file_path)
            else:
                raise ImportError("partition_docx not available")
        elif file_type == "txt":
            # Bypass partition_text as it strips newlines aggressively
            # Read raw text and create a NarrativeText element to preserve formatting
            try:
                from unstructured.documents.elements import NarrativeText
                with open(file_path, "r", encoding="utf-8") as f:
                    text = f.read()
                elements = [NarrativeText(text=text)]
            except Exception as e:
                # Fallback if something weird happens
                if partition_text:
                    elements = partition_text(filename=file_path)
                else:
                    raise ImportError(f"Error reading txt file: {e}")
        elif file_type == "html":
            if partition_html:
                elements = partition_html(filename=file_path)
            else:
                raise ImportError("partition_html not available")
        elif file_type == "image":
            if partition_image:
                elements = partition_image(filename=file_path)
            else:
                raise ImportError("partition_image not available")
        else:
            if partition:
                elements = partition(filename=file_path)
            else:
                raise ImportError("partition (auto) not available")
        
        return elements
    except Exception as e:
        raise Exception(f"Error parsing {file_type} file: {str(e)}")


def chunk_elements(elements: List[Element], chunk_size: int = CHUNK_SIZE) -> List[Dict[str, Any]]:
    """
    Chunk elements using Unstructured's chunking strategy.
    
    Args:
        elements: List of Unstructured Element objects
        chunk_size: Maximum characters per chunk
        
    Returns:
        List of dictionaries containing chunk text and metadata
    """
    try:
        # Use Unstructured's chunk_by_title for smart chunking
        chunks = chunk_by_title(
            elements,
            max_characters=chunk_size,
            combine_text_under_n_chars=0,
            new_after_n_chars=chunk_size - 50,
        )
        
        # Convert chunks to dictionaries with metadata
        chunk_dicts = []
        for chunk in chunks:
            chunk_dict = {
                "text": str(chunk),
                "metadata": {
                    "element_type": chunk.category if hasattr(chunk, "category") else "Unknown",
                    "page_number": chunk.metadata.page_number if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "page_number") else None,
                    "filename": chunk.metadata.filename if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "filename") else None,
                    "coordinates": chunk.metadata.coordinates if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "coordinates") else None,
                }
            }
            chunk_dicts.append(chunk_dict)
        
        return chunk_dicts
    except Exception as e:
        raise Exception(f"Error chunking elements: {str(e)}")


def process_uploaded_file(file_path: str, filename: str, chunk_size: int = CHUNK_SIZE) -> List[Dict[str, Any]]:
    """
    Process an uploaded file: parse and chunk.
    
    Args:
        file_path: Path to the uploaded file
        filename: Original filename
        chunk_size: Maximum characters per chunk
        
    Returns:
        List of chunk dictionaries with text and metadata
    """
    # Determine file type
    file_type = get_file_type(filename)
    # If text file, bypass unstructured entirely to preserve formatting
    if file_type == "txt":
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
            
            # Simple chunking preserving newlines
            chunks = []
            current_chunk = ""
            for line in text.splitlines(keepends=True):
                if len(current_chunk) + len(line) > chunk_size:
                    chunks.append(current_chunk)
                    current_chunk = line
                else:
                    current_chunk += line
            if current_chunk:
                chunks.append(current_chunk)
            
            return [{"text": c, "metadata": {"filename": filename}} for c in chunks]
        except Exception as e:
            # Fallback
            pass

    # Parse the document (for other formats)
    elements = parse_document(file_path, file_type)
    
    if not elements:
        raise ValueError(f"No content extracted from {filename}")
    
    # Chunk the elements
    chunks = chunk_elements(elements, chunk_size)
    
    # Add filename to metadata if not present
    for chunk in chunks:
        if not chunk["metadata"].get("filename"):
            chunk["metadata"]["filename"] = filename
    
    return chunks


def batch_process_files(file_paths: List[str], filenames: List[str], chunk_size: int = CHUNK_SIZE) -> Dict[str, Any]:
    """
    Process multiple files and combine their chunks.
    
    Args:
        file_paths: List of file paths
        filenames: List of original filenames
        chunk_size: Maximum characters per chunk
        
    Returns:
        Dictionary with all chunks and processing statistics
    """
    all_chunks = []
    stats = {
        "total_files": len(file_paths),
        "successful": 0,
        "failed": 0,
        "total_chunks": 0,
        "errors": []
    }
    
    for file_path, filename in zip(file_paths, filenames):
        try:
            chunks = process_uploaded_file(file_path, filename, chunk_size)
            all_chunks.extend(chunks)
            stats["successful"] += 1
            stats["total_chunks"] += len(chunks)
        except Exception as e:
            stats["failed"] += 1
            stats["errors"].append(f"{filename}: {str(e)}")
    
    return {
        "chunks": all_chunks,
        "stats": stats
    }
