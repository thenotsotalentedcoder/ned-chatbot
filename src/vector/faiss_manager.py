"""
FAISS vector store manager for CSIT RAG system.
Handles vector storage, indexing, and metadata-aware retrieval.
"""

import faiss
import numpy as np
import pickle
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

class FAISSManager:
    """Manages FAISS vector store with metadata support."""
    
    def __init__(self, 
                 embedding_dimension: int = 384,
                 index_type: str = "flat",
                 persist_directory: str = "faiss_index"):
        
        self.embedding_dimension = embedding_dimension
        self.index_type = index_type
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(exist_ok=True)
        
        # Initialize FAISS index
        self.index = None
        self.metadata = []  # List of metadata dicts corresponding to vectors
        self.document_store = {}  # Store full documents by ID
        
        self._initialize_index()
    
    def _initialize_index(self):
        """Initialize FAISS index based on type."""
        try:
            if self.index_type == "flat":
                self.index = faiss.IndexFlatL2(self.embedding_dimension)
            elif self.index_type == "ivf":
                # IVF index for better performance with large datasets
                nlist = 100  # Number of clusters
                quantizer = faiss.IndexFlatL2(self.embedding_dimension)
                self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dimension, nlist)
            else:
                logger.warning(f"Unknown index type {self.index_type}, using flat")
                self.index = faiss.IndexFlatL2(self.embedding_dimension)
            
            logger.info(f"Initialized FAISS {self.index_type} index with dimension {self.embedding_dimension}")
            
        except Exception as e:
            logger.error(f"Error initializing FAISS index: {e}")
            raise
    
    def add_documents(self, documents: List[Document], embeddings: np.ndarray):
        """Add documents with their embeddings to the vector store."""
        try:
            if len(documents) != len(embeddings):
                raise ValueError("Number of documents must match number of embeddings")
            
            # Convert embeddings to float32 (required by FAISS)
            embeddings = embeddings.astype(np.float32)
            
            # Validate embedding dimension
            if embeddings.shape[1] != self.embedding_dimension:
                raise ValueError(f"Embedding dimension {embeddings.shape[1]} doesn't match expected {self.embedding_dimension}")
            
            # Train IVF index if needed and not already trained
            if self.index_type == "ivf" and not self.index.is_trained:
                logger.info("Training IVF index...")
                self.index.train(embeddings)
            
            # Add vectors to index
            start_id = self.index.ntotal
            self.index.add(embeddings)
            
            # Store metadata and documents
            for i, doc in enumerate(documents):
                doc_id = f"doc_{start_id + i}"
                
                # Create metadata with document ID
                metadata = dict(doc.metadata)
                metadata['doc_id'] = doc_id
                metadata['vector_id'] = start_id + i
                
                self.metadata.append(metadata)
                
                # Store full document
                self.document_store[doc_id] = {
                    'content': doc.page_content,
                    'metadata': metadata,
                    'vector_id': start_id + i
                }
            
            logger.info(f"Added {len(documents)} documents to FAISS index. Total: {self.index.ntotal}")
            
        except Exception as e:
            logger.error(f"Error adding documents to FAISS index: {e}")
            raise
    
    def search(self, 
              query_embedding: np.ndarray, 
              k: int = 5,
              metadata_filter: Optional[Dict[str, Any]] = None) -> List[Tuple[Document, float]]:
        """Search for similar documents with optional metadata filtering."""
        
        try:
            if self.index.ntotal == 0:
                logger.warning("FAISS index is empty")
                return []
            
            # Ensure query embedding is correct shape and type
            query_embedding = query_embedding.astype(np.float32).reshape(1, -1)
            
            if query_embedding.shape[1] != self.embedding_dimension:
                raise ValueError(f"Query embedding dimension {query_embedding.shape[1]} doesn't match index dimension {self.embedding_dimension}")
            
            # Perform search
            if metadata_filter:
                # Filter by metadata before search
                filtered_results = self._search_with_metadata_filter(query_embedding, k, metadata_filter)
            else:
                # Direct search
                distances, indices = self.index.search(query_embedding, min(k, self.index.ntotal))
                filtered_results = self._format_search_results(distances[0], indices[0])
            
            logger.debug(f"Found {len(filtered_results)} similar documents")
            return filtered_results
            
        except Exception as e:
            logger.error(f"Error searching FAISS index: {e}")
            return []
    
    def _search_with_metadata_filter(self, 
                                   query_embedding: np.ndarray,
                                   k: int,
                                   metadata_filter: Dict[str, Any]) -> List[Tuple[Document, float]]:
        """Search with metadata filtering."""
        
        # Get more results than needed for filtering
        search_k = min(k * 3, self.index.ntotal)  # Search 3x to account for filtering
        distances, indices = self.index.search(query_embedding, search_k)
        
        # Filter results by metadata
        filtered_results = []
        for distance, idx in zip(distances[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for invalid indices
                continue
            
            if idx < len(self.metadata):
                metadata = self.metadata[idx]
                
                # Check if metadata matches filter
                if self._matches_filter(metadata, metadata_filter):
                    doc_id = metadata['doc_id']
                    if doc_id in self.document_store:
                        doc_data = self.document_store[doc_id]
                        document = Document(
                            page_content=doc_data['content'],
                            metadata=doc_data['metadata']
                        )
                        filtered_results.append((document, float(distance)))
                        
                        if len(filtered_results) >= k:
                            break
        
        return filtered_results
    
    def _matches_filter(self, metadata: Dict[str, Any], filter_dict: Dict[str, Any]) -> bool:
        """Check if metadata matches filter criteria."""

        for key, value in filter_dict.items():
            if key not in metadata:
                return False

            metadata_value = metadata[key]

            # Handle list values (e.g., departments, specializations)
            if isinstance(metadata_value, list):
                if isinstance(value, list):
                    # Check if any value in filter list matches any value in metadata list
                    if not any(v in metadata_value for v in value):
                        return False
                else:
                    # Check if single value is in metadata list
                    if value not in metadata_value:
                        return False
            elif isinstance(value, list):
                # Metadata is string/scalar but filter is list - check if metadata value is in filter list
                if metadata_value not in value:
                    return False
            else:
                # Direct value comparison (both scalar)
                if metadata_value != value:
                    return False

        return True
    
    def _format_search_results(self, distances: np.ndarray, indices: np.ndarray) -> List[Tuple[Document, float]]:
        """Format search results into Document objects."""
        
        results = []
        
        for distance, idx in zip(distances, indices):
            if idx == -1 or idx >= len(self.metadata):
                continue
            
            metadata = self.metadata[idx]
            doc_id = metadata['doc_id']
            
            if doc_id in self.document_store:
                doc_data = self.document_store[doc_id]
                document = Document(
                    page_content=doc_data['content'],
                    metadata=doc_data['metadata']
                )
                results.append((document, float(distance)))
        
        return results
    
    def get_document_by_id(self, doc_id: str) -> Optional[Document]:
        """Retrieve a document by its ID."""
        
        if doc_id in self.document_store:
            doc_data = self.document_store[doc_id]
            return Document(
                page_content=doc_data['content'],
                metadata=doc_data['metadata']
            )
        return None
    
    def get_all_metadata(self) -> List[Dict[str, Any]]:
        """Get all document metadata."""
        return self.metadata.copy()
    
    def get_unique_values(self, metadata_key: str) -> List[Any]:
        """Get unique values for a specific metadata key."""
        
        values = set()
        for metadata in self.metadata:
            if metadata_key in metadata:
                value = metadata[metadata_key]
                if isinstance(value, list):
                    values.update(value)
                else:
                    values.add(value)
        
        return list(values)
    
    def save_index(self, index_path: Optional[str] = None):
        """Save FAISS index and metadata to disk."""
        
        try:
            if index_path is None:
                index_path = self.persist_directory / "index.faiss"
                metadata_path = self.persist_directory / "metadata.pkl"
                documents_path = self.persist_directory / "documents.pkl"
            else:
                base_path = Path(index_path)
                index_path = base_path.with_suffix('.faiss')
                metadata_path = base_path.with_suffix('.metadata.pkl')
                documents_path = base_path.with_suffix('.documents.pkl')
            
            # Save FAISS index
            faiss.write_index(self.index, str(index_path))
            
            # Save metadata
            with open(metadata_path, 'wb') as f:
                pickle.dump(self.metadata, f)
            
            # Save document store
            with open(documents_path, 'wb') as f:
                pickle.dump(self.document_store, f)
            
            # Save index configuration
            config = {
                'embedding_dimension': self.embedding_dimension,
                'index_type': self.index_type,
                'total_documents': len(self.metadata)
            }
            
            config_path = Path(index_path).with_suffix('.config.json')
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
            
            logger.info(f"FAISS index saved to {index_path}")
            
        except Exception as e:
            logger.error(f"Error saving FAISS index: {e}")
            raise
    
    def load_index(self, index_path: Optional[str] = None):
        """Load FAISS index and metadata from disk."""
        
        try:
            if index_path is None:
                index_path = self.persist_directory / "index.faiss"
                metadata_path = self.persist_directory / "metadata.pkl"
                documents_path = self.persist_directory / "documents.pkl"
            else:
                base_path = Path(index_path)
                index_path = base_path.with_suffix('.faiss')
                metadata_path = base_path.with_suffix('.metadata.pkl')
                documents_path = base_path.with_suffix('.documents.pkl')
            
            # Check if files exist
            if not index_path.exists():
                logger.warning(f"Index file {index_path} not found")
                return False
            
            # Load FAISS index
            self.index = faiss.read_index(str(index_path))
            
            # Load metadata
            if metadata_path.exists():
                with open(metadata_path, 'rb') as f:
                    self.metadata = pickle.load(f)
            else:
                logger.warning("Metadata file not found")
                self.metadata = []
            
            # Load document store
            if documents_path.exists():
                with open(documents_path, 'rb') as f:
                    self.document_store = pickle.load(f)
            else:
                logger.warning("Document store file not found")
                self.document_store = {}
            
            logger.info(f"FAISS index loaded from {index_path}. Total documents: {len(self.metadata)}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading FAISS index: {e}")
            return False
    
    def clear_index(self):
        """Clear the index and all stored data."""
        try:
            self.index.reset()
            self.metadata.clear()
            self.document_store.clear()
            logger.info("FAISS index cleared")
        except Exception as e:
            logger.error(f"Error clearing FAISS index: {e}")
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the FAISS index."""
        
        stats = {
            'total_vectors': self.index.ntotal,
            'embedding_dimension': self.embedding_dimension,
            'index_type': self.index_type,
            'is_trained': getattr(self.index, 'is_trained', True),
            'total_documents': len(self.document_store)
        }
        
        # Metadata statistics
        if self.metadata:
            categories = {}
            departments = {}
            
            for metadata in self.metadata:
                # Count categories
                category = metadata.get('category', 'unknown')
                categories[category] = categories.get(category, 0) + 1
                
                # Count departments
                deps = metadata.get('departments', [])
                if isinstance(deps, list):
                    for dep in deps:
                        departments[dep] = departments.get(dep, 0) + 1
            
            stats['categories'] = categories
            stats['departments'] = departments
        
        return stats
    
    def get_all_documents(self) -> List[Document]:
        """
        Get all documents from the vector store.
        Used for operations like faculty name extraction.
        """
        all_documents = []

        for doc_id, doc_data in self.document_store.items():
            # Convert dict to Document object
            document = Document(
                page_content=doc_data['content'],
                metadata=doc_data['metadata']
            )
            all_documents.append(document)

        logger.info(f"Retrieved {len(all_documents)} documents from store")
        return all_documents

    def similarity_search_with_score(self,
                                   query_embedding: np.ndarray,
                                   k: int = 5,
                                   score_threshold: Optional[float] = None) -> List[Tuple[Document, float]]:
        """Similarity search with score threshold filtering."""

        results = self.search(query_embedding, k)

        if score_threshold is not None:
            # Filter by score threshold (lower distance = higher similarity)
            results = [(doc, score) for doc, score in results if score <= score_threshold]
        
        return results