"""
Context weighting system for graph-enhanced retrieval.
Calculates relevance weights based on knowledge graph and conversation context.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
import math

logger = logging.getLogger(__name__)

class ContextWeighter:
    """Calculates context weights for graph-enhanced vector retrieval."""
    
    def __init__(self, knowledge_graph, max_graph_distance: int = 3):
        self.knowledge_graph = knowledge_graph
        self.max_graph_distance = max_graph_distance
        
        # Weighting parameters
        self.recency_decay = 0.8  # How much recent topics are weighted
        self.distance_penalty = 0.7  # Penalty for graph distance
        self.emotion_boost = 0.3  # Boost for emotionally relevant topics
        self.repetition_boost = 0.5  # Boost for repeated concepts
    
    def calculate_context_weights(self, 
                                query_concepts: List[str],
                                conversation_session,
                                all_document_concepts: List[str]) -> Dict[str, float]:
        """Calculate context weights for all potential concepts."""
        
        context_weights = {}
        
        # Get current conversation context
        conv_context = conversation_session.get_current_context()
        
        # Calculate weights for each concept
        for concept in all_document_concepts:
            weight = self._calculate_single_concept_weight(
                concept, query_concepts, conv_context
            )
            
            if weight > 0:
                context_weights[concept] = weight
        
        # Normalize weights
        context_weights = self._normalize_weights(context_weights)
        
        logger.debug(f"Calculated context weights for {len(context_weights)} concepts")
        return context_weights
    
    def _calculate_single_concept_weight(self, 
                                       concept: str,
                                       query_concepts: List[str],
                                       conv_context: Dict[str, Any]) -> float:
        """Calculate weight for a single concept."""
        
        base_weight = 0.0
        
        # 1. Direct mention in query
        if concept in query_concepts:
            base_weight = 1.0
        
        # 2. Graph-based relationship to query concepts
        graph_weight = self._calculate_graph_weight(concept, query_concepts)
        base_weight = max(base_weight, graph_weight)
        
        # 3. Conversation context weight
        context_weight = self._calculate_conversation_weight(concept, conv_context)
        base_weight += context_weight
        
        # 4. Emotional relevance
        emotional_weight = self._calculate_emotional_weight(concept, conv_context)
        base_weight += emotional_weight
        
        # 5. Repetition boost
        repetition_weight = self._calculate_repetition_weight(concept, conv_context)
        base_weight += repetition_weight
        
        # Cap the weight at a reasonable maximum
        return min(base_weight, 2.0)
    
    def _calculate_graph_weight(self, concept: str, query_concepts: List[str]) -> float:
        """Calculate weight based on graph distance to query concepts."""
        
        if not query_concepts or concept not in self.knowledge_graph.graph:
            return 0.0
        
        max_weight = 0.0
        
        for query_concept in query_concepts:
            if query_concept in self.knowledge_graph.graph:
                # Get related concepts within max distance
                related = self.knowledge_graph.get_related_concepts(
                    query_concept, self.max_graph_distance
                )
                
                for related_concept, strength, distance in related:
                    if related_concept == concept:
                        # Apply distance penalty
                        distance_weight = strength * (self.distance_penalty ** distance)
                        max_weight = max(max_weight, distance_weight)
                        break
        
        return max_weight
    
    def _calculate_conversation_weight(self, concept: str, conv_context: Dict[str, Any]) -> float:
        """Calculate weight based on conversation history."""
        
        weight = 0.0
        
        # Recent topics get higher weight
        recent_topics = conv_context.get('recent_topics', [])
        if concept in recent_topics:
            # More recent = higher weight
            position = len(recent_topics) - recent_topics.index(concept)
            weight += 0.5 * (self.recency_decay ** (len(recent_topics) - position))
        
        # Context weights from conversation session
        context_weights = conv_context.get('context_weights', {})
        if concept in context_weights:
            weight += context_weights[concept] * 0.3
        
        # Primary interests get boost
        primary_interests = conv_context.get('primary_interests', [])
        if concept in primary_interests:
            weight += 0.4
        
        return weight
    
    def _calculate_emotional_weight(self, concept: str, conv_context: Dict[str, Any]) -> float:
        """Calculate weight based on emotional relevance."""
        
        emotional_state = conv_context.get('emotional_state', 'neutral')
        
        if emotional_state == 'neutral':
            return 0.0
        
        # Define emotional concept mappings
        emotional_concepts = {
            'worried': ['reassurance', 'confidence', 'success', 'practical', 'job_readiness'],
            'anxious': ['confidence', 'support', 'success', 'career_prospects'],
            'confused': ['clarity', 'comparison', 'practical', 'curriculum'],
            'curious': ['career_prospects', 'salary', 'companies', 'alumni']
        }
        
        relevant_concepts = emotional_concepts.get(emotional_state, [])
        
        # Check if concept is emotionally relevant
        for relevant in relevant_concepts:
            if relevant.lower() in concept.lower() or concept.lower() in relevant.lower():
                return self.emotion_boost
        
        return 0.0
    
    def _calculate_repetition_weight(self, concept: str, conv_context: Dict[str, Any]) -> float:
        """Calculate weight based on concept repetition."""
        
        # Get repetition count from context weights
        context_weights = conv_context.get('context_weights', {})
        
        if concept in context_weights:
            # Higher context weight indicates more repetition
            repetition_factor = min(context_weights[concept], 2.0)  # Cap at 2.0
            return self.repetition_boost * (repetition_factor / 2.0)
        
        return 0.0
    
    def _normalize_weights(self, weights: Dict[str, float]) -> Dict[str, float]:
        """Normalize weights to reasonable range."""
        
        if not weights:
            return {}
        
        max_weight = max(weights.values())
        if max_weight == 0:
            return weights
        
        # Scale weights to 0-1 range, but preserve relative differences
        normalized = {}
        for concept, weight in weights.items():
            normalized[concept] = weight / max_weight
        
        return normalized
    
    def get_top_weighted_concepts(self, weights: Dict[str, float], top_k: int = 10) -> List[Tuple[str, float]]:
        """Get top K weighted concepts."""
        
        sorted_weights = sorted(weights.items(), key=lambda x: x[1], reverse=True)
        return sorted_weights[:top_k]
    
    def enhance_query_with_context(self, 
                                 original_query: str,
                                 context_weights: Dict[str, float],
                                 max_context_terms: int = 3) -> str:
        """Enhance query with top context terms."""
        
        if not context_weights:
            return original_query
        
        # Get top weighted concepts that aren't already in the query
        query_lower = original_query.lower()
        context_terms = []
        
        for concept, weight in sorted(context_weights.items(), key=lambda x: x[1], reverse=True):
            if len(context_terms) >= max_context_terms:
                break
            
            # Add if not already in query and weight is significant
            if concept.lower() not in query_lower and weight > 0.3:
                context_terms.append(concept)
        
        # Build enhanced query
        if context_terms:
            enhanced_query = f"{original_query} [Context: {', '.join(context_terms)}]"
            logger.debug(f"Enhanced query with context: {context_terms}")
            return enhanced_query
        
        return original_query
    
    def calculate_document_relevance_score(self,
                                         document_concepts: List[str],
                                         context_weights: Dict[str, float]) -> float:
        """Calculate relevance score for a document based on its concepts."""
        
        if not document_concepts or not context_weights:
            return 0.0
        
        total_score = 0.0
        matched_concepts = 0
        
        for concept in document_concepts:
            if concept in context_weights:
                total_score += context_weights[concept]
                matched_concepts += 1
        
        # Average score with penalty for low concept coverage
        if matched_concepts == 0:
            return 0.0
        
        avg_score = total_score / matched_concepts
        
        # Apply coverage penalty/boost
        coverage_ratio = matched_concepts / len(document_concepts)
        coverage_factor = 0.8 + (0.4 * coverage_ratio)  # 0.8 to 1.2 range
        
        final_score = avg_score * coverage_factor
        
        return min(final_score, 1.0)  # Cap at 1.0
    
    def get_context_explanation(self, 
                              weights: Dict[str, float],
                              conv_context: Dict[str, Any]) -> Dict[str, Any]:
        """Get explanation of context weighting decisions."""
        
        explanation = {
            'emotional_state': conv_context.get('emotional_state', 'neutral'),
            'decision_stage': conv_context.get('decision_stage', 'exploration'),
            'primary_interests': conv_context.get('primary_interests', []),
            'recent_topics': conv_context.get('recent_topics', []),
            'top_weighted_concepts': self.get_top_weighted_concepts(weights, 5),
            'context_reasoning': self._generate_context_reasoning(weights, conv_context)
        }
        
        return explanation
    
    def _generate_context_reasoning(self, 
                                  weights: Dict[str, float],
                                  conv_context: Dict[str, Any]) -> List[str]:
        """Generate human-readable reasoning for context decisions."""
        
        reasoning = []
        
        # Emotional state reasoning
        emotional_state = conv_context.get('emotional_state', 'neutral')
        if emotional_state != 'neutral':
            reasoning.append(f"Prioritizing {emotional_state}-relevant information")
        
        # Decision stage reasoning
        decision_stage = conv_context.get('decision_stage', 'exploration')
        if decision_stage == 'comparison':
            reasoning.append("Focusing on comparative information")
        elif decision_stage == 'decision':
            reasoning.append("Providing conclusive guidance")
        
        # Primary interests
        primary_interests = conv_context.get('primary_interests', [])
        if primary_interests:
            reasoning.append(f"Emphasizing topics: {', '.join(primary_interests[:3])}")
        
        # Conversation continuity
        recent_topics = conv_context.get('recent_topics', [])
        if recent_topics:
            reasoning.append(f"Building on recent discussion: {', '.join(recent_topics[-2:])}")
        
        return reasoning