"""
Utility functions for vector operations in CSIT RAG system.
"""

import numpy as np
import logging
from typing import List, Dict, Any, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity
import json

logger = logging.getLogger(__name__)

class VectorUtils:
    """Utility functions for vector operations."""
    
    @staticmethod
    def calculate_cosine_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings."""
        try:
            # Ensure embeddings are 2D
            if embedding1.ndim == 1:
                embedding1 = embedding1.reshape(1, -1)
            if embedding2.ndim == 1:
                embedding2 = embedding2.reshape(1, -1)
            
            similarity = cosine_similarity(embedding1, embedding2)[0][0]
            return float(similarity)
        except Exception as e:
            logger.error(f"Error calculating cosine similarity: {e}")
            return 0.0
    
    @staticmethod
    def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings to unit length."""
        try:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1  # Avoid division by zero
            return embeddings / norms
        except Exception as e:
            logger.error(f"Error normalizing embeddings: {e}")
            return embeddings
    
    @staticmethod
    def calculate_centroid(embeddings: List[np.ndarray]) -> Optional[np.ndarray]:
        """Calculate centroid of a list of embeddings."""
        if not embeddings:
            return None
        
        try:
            stacked = np.stack(embeddings)
            centroid = np.mean(stacked, axis=0)
            return centroid
        except Exception as e:
            logger.error(f"Error calculating centroid: {e}")
            return None
    
    @staticmethod
    def find_outliers(embeddings: List[np.ndarray], threshold: float = 2.0) -> List[int]:
        """Find outlier embeddings based on distance from centroid."""
        if len(embeddings) < 3:
            return []
        
        try:
            centroid = VectorUtils.calculate_centroid(embeddings)
            if centroid is None:
                return []
            
            distances = []
            for embedding in embeddings:
                distance = np.linalg.norm(embedding - centroid)
                distances.append(distance)
            
            # Calculate z-scores
            mean_distance = np.mean(distances)
            std_distance = np.std(distances)
            
            if std_distance == 0:
                return []
            
            outliers = []
            for i, distance in enumerate(distances):
                z_score = abs(distance - mean_distance) / std_distance
                if z_score > threshold:
                    outliers.append(i)
            
            return outliers
        except Exception as e:
            logger.error(f"Error finding outliers: {e}")
            return []
    
    @staticmethod
    def cluster_embeddings(embeddings: List[np.ndarray], 
                         n_clusters: int = 3) -> Dict[int, List[int]]:
        """Simple k-means clustering of embeddings."""
        if len(embeddings) < n_clusters:
            # Return single cluster if not enough embeddings
            return {0: list(range(len(embeddings)))}
        
        try:
            from sklearn.cluster import KMeans
            
            # Stack embeddings
            X = np.stack(embeddings)
            
            # Perform k-means clustering
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            cluster_labels = kmeans.fit_predict(X)
            
            # Group indices by cluster
            clusters = {}
            for i, label in enumerate(cluster_labels):
                if label not in clusters:
                    clusters[label] = []
                clusters[label].append(i)
            
            return clusters
        except ImportError:
            logger.warning("scikit-learn not available for clustering")
            return {0: list(range(len(embeddings)))}
        except Exception as e:
            logger.error(f"Error clustering embeddings: {e}")
            return {0: list(range(len(embeddings)))}
    
    @staticmethod
    def calculate_embedding_diversity(embeddings: List[np.ndarray]) -> float:
        """Calculate diversity score for a set of embeddings."""
        if len(embeddings) < 2:
            return 0.0
        
        try:
            # Calculate pairwise similarities
            similarities = []
            for i in range(len(embeddings)):
                for j in range(i + 1, len(embeddings)):
                    sim = VectorUtils.calculate_cosine_similarity(embeddings[i], embeddings[j])
                    similarities.append(sim)
            
            # Diversity is inverse of average similarity
            avg_similarity = np.mean(similarities)
            diversity = 1.0 - avg_similarity
            
            return max(0.0, diversity)  # Ensure non-negative
        except Exception as e:
            logger.error(f"Error calculating embedding diversity: {e}")
            return 0.0
    
    @staticmethod
    def find_most_similar_pairs(embeddings: List[np.ndarray], 
                              top_k: int = 5) -> List[Tuple[int, int, float]]:
        """Find the most similar pairs of embeddings."""
        if len(embeddings) < 2:
            return []
        
        try:
            similarities = []
            
            for i in range(len(embeddings)):
                for j in range(i + 1, len(embeddings)):
                    sim = VectorUtils.calculate_cosine_similarity(embeddings[i], embeddings[j])
                    similarities.append((i, j, sim))
            
            # Sort by similarity (descending)
            similarities.sort(key=lambda x: x[2], reverse=True)
            
            return similarities[:top_k]
        except Exception as e:
            logger.error(f"Error finding similar pairs: {e}")
            return []
    
    @staticmethod
    def embedding_statistics(embeddings: List[np.ndarray]) -> Dict[str, Any]:
        """Calculate statistics for a set of embeddings."""
        if not embeddings:
            return {'status': 'empty'}
        
        try:
            # Stack embeddings
            stacked = np.stack(embeddings)
            
            stats = {
                'count': len(embeddings),
                'dimension': stacked.shape[1],
                'mean_norm': float(np.mean(np.linalg.norm(stacked, axis=1))),
                'std_norm': float(np.std(np.linalg.norm(stacked, axis=1))),
                'min_norm': float(np.min(np.linalg.norm(stacked, axis=1))),
                'max_norm': float(np.max(np.linalg.norm(stacked, axis=1))),
                'diversity_score': VectorUtils.calculate_embedding_diversity(embeddings)
            }
            
            # Calculate centroid statistics
            centroid = VectorUtils.calculate_centroid(embeddings)
            if centroid is not None:
                stats['centroid_norm'] = float(np.linalg.norm(centroid))
                
                # Average distance to centroid
                distances = [np.linalg.norm(emb - centroid) for emb in embeddings]
                stats['avg_distance_to_centroid'] = float(np.mean(distances))
                stats['std_distance_to_centroid'] = float(np.std(distances))
            
            return stats
        except Exception as e:
            logger.error(f"Error calculating embedding statistics: {e}")
            return {'status': 'error', 'message': str(e)}
    
    @staticmethod
    def save_embeddings(embeddings: List[np.ndarray], 
                       metadata: List[Dict[str, Any]], 
                       filepath: str):
        """Save embeddings and metadata to file."""
        try:
            data = {
                'embeddings': [emb.tolist() for emb in embeddings],
                'metadata': metadata,
                'stats': VectorUtils.embedding_statistics(embeddings)
            }
            
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2)
            
            logger.info(f"Saved {len(embeddings)} embeddings to {filepath}")
        except Exception as e:
            logger.error(f"Error saving embeddings: {e}")
    
    @staticmethod
    def load_embeddings(filepath: str) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
        """Load embeddings and metadata from file."""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            embeddings = [np.array(emb) for emb in data['embeddings']]
            metadata = data['metadata']
            
            logger.info(f"Loaded {len(embeddings)} embeddings from {filepath}")
            return embeddings, metadata
        except Exception as e:
            logger.error(f"Error loading embeddings: {e}")
            return [], []
    
    @staticmethod
    def reduce_dimensionality(embeddings: List[np.ndarray], 
                            target_dim: int = 2,
                            method: str = 'pca') -> Optional[List[np.ndarray]]:
        """Reduce dimensionality of embeddings for visualization."""
        if len(embeddings) < target_dim:
            return None
        
        try:
            stacked = np.stack(embeddings)
            
            if method == 'pca':
                from sklearn.decomposition import PCA
                reducer = PCA(n_components=target_dim)
            elif method == 'tsne':
                from sklearn.manifold import TSNE
                reducer = TSNE(n_components=target_dim, random_state=42)
            else:
                logger.error(f"Unknown dimensionality reduction method: {method}")
                return None
            
            reduced = reducer.fit_transform(stacked)
            return [reduced[i] for i in range(len(reduced))]
            
        except ImportError:
            logger.warning(f"scikit-learn not available for {method}")
            return None
        except Exception as e:
            logger.error(f"Error reducing dimensionality: {e}")
            return None
    
    @staticmethod
    def find_representative_embeddings(embeddings: List[np.ndarray], 
                                     n_representatives: int = 5) -> List[int]:
        """Find representative embeddings that best represent the collection."""
        if len(embeddings) <= n_representatives:
            return list(range(len(embeddings)))
        
        try:
            # Use k-means clustering to find representatives
            clusters = VectorUtils.cluster_embeddings(embeddings, n_representatives)
            
            representatives = []
            for cluster_id, indices in clusters.items():
                if not indices:
                    continue
                
                # Find centroid of cluster
                cluster_embeddings = [embeddings[i] for i in indices]
                centroid = VectorUtils.calculate_centroid(cluster_embeddings)
                
                # Find embedding closest to centroid
                best_idx = indices[0]
                best_distance = float('inf')
                
                for idx in indices:
                    distance = np.linalg.norm(embeddings[idx] - centroid)
                    if distance < best_distance:
                        best_distance = distance
                        best_idx = idx
                
                representatives.append(best_idx)
            
            return representatives
        except Exception as e:
            logger.error(f"Error finding representative embeddings: {e}")
            return list(range(min(n_representatives, len(embeddings))))