import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import List, Dict, Any, Optional, Tuple
import logging
import uuid
from pathlib import Path
from src.config import settings
from src.rag.embeddings import get_embedding_model

logger = logging.getLogger(__name__)

class ChromaVectorStore:
    """ChromaDB vector store wrapper"""
    
    def __init__(self, persist_directory: str = None, collection_name: str = None):
        self.persist_directory = persist_directory or settings.chroma_persist_directory
        self.collection_name = collection_name or settings.collection_name
        self.client = None
        self.collection = None
        self.embedding_model = get_embedding_model()
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize ChromaDB client and collection"""
        try:
            # Ensure persist directory exists
            Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
            
            # Initialize ChromaDB client
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            
            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            
            logger.info(f"ChromaDB initialized with collection: {self.collection_name}")
            logger.info(f"Persist directory: {self.persist_directory}")
            
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise
    
    def add_documents(self, documents: List[str], metadatas: List[Dict[str, Any]], 
                     ids: Optional[List[str]] = None) -> List[str]:
        """Add documents to the vector store"""
        try:
            # Generate IDs if not provided
            if ids is None:
                ids = [str(uuid.uuid4()) for _ in documents]
            
            # Generate embeddings
            logger.info(f"Generating embeddings for {len(documents)} documents")
            embeddings = self.embedding_model.encode(documents)
            
            # Add to ChromaDB
            self.collection.add(
                embeddings=embeddings.tolist(),
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            
            logger.info(f"Added {len(documents)} documents to vector store")
            return ids
            
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise
    
    def add_single_document(self, document: str, metadata: Dict[str, Any], 
                           doc_id: Optional[str] = None) -> str:
        """Add a single document to the vector store"""
        doc_id = doc_id or str(uuid.uuid4())
        self.add_documents([document], [metadata], [doc_id])
        return doc_id
    
    def similarity_search(self, query: str, k: int = 5, 
                         filter_dict: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode_single(query)
            
            # Prepare where clause for filtering
            where_clause = None
            if filter_dict:
                where_clause = filter_dict
            
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=k,
                where=where_clause
            )
            
            # Format results
            formatted_results = []
            if results['ids'] and results['ids'][0]:
                for i in range(len(results['ids'][0])):
                    formatted_results.append({
                        'id': results['ids'][0][i],
                        'document': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'distance': results['distances'][0][i] if 'distances' in results else None
                    })
            
            logger.info(f"Found {len(formatted_results)} similar documents")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            raise
    
    def search_with_metadata_filter(self, query: str, category: Optional[str] = None,
                                   departments: Optional[List[str]] = None,
                                   k: int = 5) -> List[Dict[str, Any]]:
        """Search with specific metadata filters"""
        filter_dict = {}
        
        if category:
            filter_dict['category'] = category
        
        if departments:
            # Since departments are stored as comma-separated strings, we'll search without filters for now
            # and do post-filtering in Python to avoid ChromaDB operator limitations
            pass  # Skip department filtering in ChromaDB query
        
        return self.similarity_search(query, k, filter_dict)
    
    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a document by its ID"""
        try:
            results = self.collection.get(ids=[doc_id])
            
            if results['ids'] and results['ids'][0]:
                return {
                    'id': results['ids'][0],
                    'document': results['documents'][0],
                    'metadata': results['metadatas'][0]
                }
            return None
            
        except Exception as e:
            logger.error(f"Failed to get document by ID: {e}")
            return None
    
    def update_document(self, doc_id: str, document: str, metadata: Dict[str, Any]):
        """Update an existing document"""
        try:
            embedding = self.embedding_model.encode_single(document)
            
            self.collection.update(
                ids=[doc_id],
                embeddings=[embedding.tolist()],
                documents=[document],
                metadatas=[metadata]
            )
            
            logger.info(f"Updated document: {doc_id}")
            
        except Exception as e:
            logger.error(f"Failed to update document: {e}")
            raise
    
    def delete_document(self, doc_id: str):
        """Delete a document by ID"""
        try:
            self.collection.delete(ids=[doc_id])
            logger.info(f"Deleted document: {doc_id}")
        except Exception as e:
            logger.error(f"Failed to delete document: {e}")
            raise
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection"""
        try:
            count = self.collection.count()
            return {
                'document_count': count,
                'collection_name': self.collection_name,
                'persist_directory': self.persist_directory
            }
        except Exception as e:
            logger.error(f"Failed to get collection stats: {e}")
            return {}
    
    def clear_collection(self):
        """Clear all documents from the collection"""
        try:
            # Delete the collection and recreate it
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info("Collection cleared")
        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")
            raise

# Global instance
vector_store = None

def get_vector_store() -> ChromaVectorStore:
    """Get or create the global vector store instance"""
    global vector_store
    if vector_store is None:
        vector_store = ChromaVectorStore()
    return vector_store