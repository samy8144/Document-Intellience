"""
Utility functions for file handling and validation.
"""

import os
import shutil
from pathlib import Path
from typing import Optional
from config import SUPPORTED_EXTENSIONS, UPLOADS_DIR


def validate_file_type(filename: str) -> bool:
    """
    Validate if the file type is supported.
    
    Args:
        filename: Name of the file to validate
        
    Returns:
        True if file type is supported, False otherwise
    """
    file_ext = Path(filename).suffix.lower()
    return file_ext in SUPPORTED_EXTENSIONS


def get_file_type(filename: str) -> Optional[str]:
    """
    Get the file type category for processing.
    
    Args:
        filename: Name of the file
        
    Returns:
        File type category (pdf, docx, txt, html, image) or None
    """
    file_ext = Path(filename).suffix.lower()
    return SUPPORTED_EXTENSIONS.get(file_ext)


def save_uploaded_file(uploaded_file) -> str:
    """
    Save an uploaded file to the uploads directory.
    
    Args:
        uploaded_file: Streamlit UploadedFile object
        
    Returns:
        Path to the saved file
    """
    file_path = UPLOADS_DIR / uploaded_file.name
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return str(file_path)


def cleanup_temp_files(directory: Optional[str] = None) -> None:
    """
    Clean up temporary files in the uploads directory.
    
    Args:
        directory: Directory to clean up (defaults to UPLOADS_DIR)
    """
    cleanup_dir = Path(directory) if directory else UPLOADS_DIR
    if cleanup_dir.exists():
        for file in cleanup_dir.iterdir():
            if file.is_file():
                file.unlink()


def format_metadata(metadata: dict) -> str:
    """
    Format metadata dictionary into a readable string.
    
    Args:
        metadata: Metadata dictionary
        
    Returns:
        Formatted metadata string
    """
    parts = []
    
    if "filename" in metadata:
        parts.append(f"**File:** {metadata['filename']}")
    
    if "page_number" in metadata and metadata["page_number"]:
        parts.append(f"**Page:** {metadata['page_number']}")
    
    if "element_type" in metadata:
        parts.append(f"**Type:** {metadata['element_type']}")
    
    return " | ".join(parts) if parts else "No metadata available"


def truncate_text(text: str, max_length: int = 200) -> str:
    """
    Truncate text to a maximum length with ellipsis.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."
