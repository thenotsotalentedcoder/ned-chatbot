"""
Advanced text splitter for CSIT RAG system.
Wrapper around LangChain's text splitters with educational domain optimizations.
"""

import logging
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

class AdvancedTextSplitter:
    """Advanced text splitter with educational domain optimizations."""
    
    def __init__(self, 
                 chunk_size: int = 1000,
                 chunk_overlap: int = 200):
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Educational domain-specific separators
        self.separators = [
            "\n\n",  # Paragraphs
            "\n",    # Lines
            ".",     # Sentences
            " ",     # Words
            ""       # Characters
        ]
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=self.separators
        )
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks."""
        try:
            split_docs = self.splitter.split_documents(documents)
            logger.info(f"Split {len(documents)} documents into {len(split_docs)} chunks")
            return split_docs
        except Exception as e:
            logger.error(f"Error splitting documents: {e}")
            return documents
    
    def split_text(self, text: str) -> List[str]:
        """Split text into chunks."""
        try:
            chunks = self.splitter.split_text(text)
            return chunks
        except Exception as e:
            logger.error(f"Error splitting text: {e}")
            return [text]