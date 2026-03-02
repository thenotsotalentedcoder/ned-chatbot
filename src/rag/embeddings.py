from sentence_transformers import SentenceTransformer
from typing import List, Union
import numpy as np
import logging
from src.config import settings

logger = logging.getLogger(__name__)

class EmbeddingModel:
    """Wrapper for Sentence Transformers embedding model"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.embedding_model
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the sentence transformer model"""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise
    
    def encode(self, texts: Union[str, List[str]], **kwargs) -> np.ndarray:
        """Encode text(s) into embeddings"""
        if not self.model:
            raise RuntimeError("Embedding model not loaded")
        
        if isinstance(texts, str):
            texts = [texts]
        
        try:
            embeddings = self.model.encode(texts, **kwargs)
            logger.debug(f"Generated embeddings for {len(texts)} texts")
            return embeddings
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise
    
    def encode_single(self, text: str, **kwargs) -> np.ndarray:
        """Encode a single text into embedding"""
        embedding = self.encode([text], **kwargs)
        return embedding[0] if len(embedding) > 0 else np.array([])
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model"""
        if not self.model:
            raise RuntimeError("Embedding model not loaded")
        return self.model.get_sentence_embedding_dimension()
    
    def similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings"""
        # Normalize embeddings
        embedding1_norm = embedding1 / np.linalg.norm(embedding1)
        embedding2_norm = embedding2 / np.linalg.norm(embedding2)
        
        # Calculate cosine similarity
        similarity = np.dot(embedding1_norm, embedding2_norm)
        return float(similarity)
    
    def batch_similarity(self, query_embedding: np.ndarray, 
                        document_embeddings: List[np.ndarray]) -> List[float]:
        """Calculate similarities between query and multiple documents"""
        similarities = []
        for doc_embedding in document_embeddings:
            sim = self.similarity(query_embedding, doc_embedding)
            similarities.append(sim)
        return similarities

# Global instance
embedding_model = None

def get_embedding_model() -> EmbeddingModel:
    """Get or create the global embedding model instance"""
    global embedding_model
    if embedding_model is None:
        embedding_model = EmbeddingModel()
    return embedding_model

def encode_text(text: str) -> np.ndarray:
    """Convenience function to encode text using global model"""
    model = get_embedding_model()
    return model.encode_single(text)

def encode_texts(texts: List[str]) -> np.ndarray:
    """Convenience function to encode multiple texts using global model"""
    model = get_embedding_model()
    return model.encode(texts)