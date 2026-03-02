"""
Embedding manager for CSIT RAG system.
Handles sentence-transformers embeddings with LangChain integration.
"""

import logging
from typing import List, Optional
from sentence_transformers import SentenceTransformer
import numpy as np
from pathlib import Path
import pickle
import hashlib

logger = logging.getLogger(__name__)

class EmbeddingManager:
    """Manages embeddings using sentence-transformers with caching."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", cache_dir: str = ".embedding_cache"):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self._model = None
        self._load_model()
    
    def _load_model(self):
        """Load sentence-transformers model."""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            logger.info(f"Model loaded successfully. Embedding dimension: {self._model.get_sentence_embedding_dimension()}")
        except Exception as e:
            logger.error(f"Error loading embedding model: {e}")
            raise
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings."""
        if self._model:
            return self._model.get_sentence_embedding_dimension()
        return 384  # Default for all-MiniLM-L6-v2
    
    def embed_texts(self, texts: List[str], use_cache: bool = True) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        if not texts:
            return np.array([])
        
        if use_cache:
            return self._embed_with_cache(texts)
        else:
            return self._embed_direct(texts)
    
    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a single query."""
        try:
            embedding = self._model.encode([query], convert_to_numpy=True)
            return embedding[0]  # Return single embedding
        except Exception as e:
            logger.error(f"Error generating query embedding: {e}")
            return np.array([])
    
    def _embed_direct(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings directly without caching."""
        try:
            logger.info(f"Generating embeddings for {len(texts)} texts")
            embeddings = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
            return embeddings
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            return np.array([])
    
    def _embed_with_cache(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings with caching for efficiency."""
        embeddings = []
        texts_to_embed = []
        indices_to_embed = []
        
        # Check cache for each text
        for i, text in enumerate(texts):
            cache_key = self._get_cache_key(text)
            cached_embedding = self._load_from_cache(cache_key)
            
            if cached_embedding is not None:
                embeddings.append(cached_embedding)
            else:
                embeddings.append(None)
                texts_to_embed.append(text)
                indices_to_embed.append(i)
        
        # Generate embeddings for uncached texts
        if texts_to_embed:
            logger.info(f"Generating embeddings for {len(texts_to_embed)} new texts")
            new_embeddings = self._embed_direct(texts_to_embed)
            
            # Save to cache and update embeddings list
            for i, embedding in enumerate(new_embeddings):
                original_index = indices_to_embed[i]
                text = texts_to_embed[i]
                cache_key = self._get_cache_key(text)
                
                # Save to cache
                self._save_to_cache(cache_key, embedding)
                
                # Update embeddings list
                embeddings[original_index] = embedding
        
        # Convert to numpy array
        return np.array(embeddings)
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        # Use hash of text + model name for unique key
        content = f"{text}_{self.model_name}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def _load_from_cache(self, cache_key: str) -> Optional[np.ndarray]:
        """Load embedding from cache."""
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        try:
            if cache_file.exists():
                with open(cache_file, 'rb') as f:
                    return pickle.load(f)
        except Exception as e:
            logger.warning(f"Error loading from cache {cache_key}: {e}")
        return None
    
    def _save_to_cache(self, cache_key: str, embedding: np.ndarray):
        """Save embedding to cache."""
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(embedding, f)
        except Exception as e:
            logger.warning(f"Error saving to cache {cache_key}: {e}")
    
    def clear_cache(self):
        """Clear all cached embeddings."""
        try:
            for cache_file in self.cache_dir.glob("*.pkl"):
                cache_file.unlink()
            logger.info("Embedding cache cleared")
        except Exception as e:
            logger.error(f"Error clearing cache: {e}")
    
    def get_cache_info(self) -> dict:
        """Get information about cache usage."""
        cache_files = list(self.cache_dir.glob("*.pkl"))
        total_size = sum(f.stat().st_size for f in cache_files)
        
        return {
            'cached_items': len(cache_files),
            'total_size_mb': total_size / (1024 * 1024),
            'cache_directory': str(self.cache_dir)
        }