"""
Conversation session management for CSIT RAG system.
Tracks user journey through knowledge graph and maintains context.
"""

import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import uuid

logger = logging.getLogger(__name__)

@dataclass
class ConversationTurn:
    """Represents a single turn in the conversation."""
    turn_id: str
    timestamp: datetime
    user_query: str
    detected_concepts: List[str]
    detected_departments: List[str]
    emotional_state: str
    intent: str
    response_concepts: List[str]
    graph_path: List[str]  # Path through knowledge graph

@dataclass
class ConversationSession:
    """Manages a conversation session with graph-based context tracking."""
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    start_time: datetime = field(default_factory=datetime.now)
    turns: List[ConversationTurn] = field(default_factory=list)
    current_emotional_state: str = "neutral"
    decision_stage: str = "exploration"  # exploration, comparison, decision
    primary_interests: List[str] = field(default_factory=list)
    asked_topics: set = field(default_factory=set)
    conversation_path: List[str] = field(default_factory=list)  # Concepts traversed
    context_weights: Dict[str, float] = field(default_factory=dict)
    
    def add_turn(self, 
                 user_query: str,
                 detected_concepts: List[str],
                 detected_departments: List[str],
                 emotional_state: str,
                 intent: str,
                 response_concepts: List[str],
                 graph_path: List[str]):
        """Add a new conversation turn."""
        
        turn = ConversationTurn(
            turn_id=str(uuid.uuid4()),
            timestamp=datetime.now(),
            user_query=user_query,
            detected_concepts=detected_concepts,
            detected_departments=detected_departments,
            emotional_state=emotional_state,
            intent=intent,
            response_concepts=response_concepts,
            graph_path=graph_path
        )
        
        self.turns.append(turn)
        
        # Update session state
        self._update_session_state(turn)
        
        logger.info(f"Added conversation turn {turn.turn_id} to session {self.session_id}")
    
    def _update_session_state(self, turn: ConversationTurn):
        """Update session state based on new turn."""
        
        # Update emotional state
        if turn.emotional_state != "neutral":
            self.current_emotional_state = turn.emotional_state
        
        # Update decision stage based on intent progression
        self._update_decision_stage(turn)
        
        # Update primary interests
        self._update_primary_interests(turn.detected_concepts, turn.detected_departments)
        
        # Add topics to asked set
        self.asked_topics.update(turn.detected_concepts)
        
        # Update conversation path
        self._update_conversation_path(turn.graph_path)
        
        # Update context weights
        self._update_context_weights(turn)
    
    def _update_decision_stage(self, turn: ConversationTurn):
        """Update decision stage based on conversation flow."""
        intent = turn.intent
        
        # Simple state machine for decision progression
        if self.decision_stage == "exploration":
            if intent in ["comparison", "career_inquiry"] and len(self.turns) > 1:
                self.decision_stage = "comparison"
        elif self.decision_stage == "comparison":
            if intent == "concern" or "anxiety" in turn.emotional_state:
                self.decision_stage = "decision"
    
    def _update_primary_interests(self, concepts: List[str], departments: List[str]):
        """Update primary interests based on repeated mentions."""
        
        # Count mentions across all turns
        concept_counts = {}
        department_counts = {}
        
        for turn in self.turns:
            for concept in turn.detected_concepts:
                concept_counts[concept] = concept_counts.get(concept, 0) + 1
            for dept in turn.detected_departments:
                department_counts[dept] = department_counts.get(dept, 0) + 1
        
        # Update primary interests (mentioned more than once)
        primary_concepts = [c for c, count in concept_counts.items() if count > 1]
        primary_departments = [d for d, count in department_counts.items() if count > 1]
        
        self.primary_interests = primary_concepts + primary_departments
    
    def _update_conversation_path(self, graph_path: List[str]):
        """Update the conversation path through knowledge graph."""
        
        # Add new concepts to conversation path
        for concept in graph_path:
            if concept not in self.conversation_path:
                self.conversation_path.append(concept)
        
        # Keep path to reasonable length (last 10 concepts)
        if len(self.conversation_path) > 10:
            self.conversation_path = self.conversation_path[-10:]
    
    def _update_context_weights(self, turn: ConversationTurn):
        """Update context weights based on recency and importance."""
        
        # Decay existing weights
        decay_factor = 0.9
        for concept in self.context_weights:
            self.context_weights[concept] *= decay_factor
        
        # Add new weights for current turn concepts
        for concept in turn.detected_concepts:
            self.context_weights[concept] = 1.0  # Fresh weight
        
        for concept in turn.response_concepts:
            self.context_weights[concept] = self.context_weights.get(concept, 0) + 0.5
        
        # Boost weights for repeated concepts
        for concept in self.primary_interests:
            if concept in self.context_weights:
                self.context_weights[concept] *= 1.2
        
        # Clean up very low weights
        self.context_weights = {
            k: v for k, v in self.context_weights.items() if v > 0.1
        }
    
    def get_current_context(self) -> Dict[str, Any]:
        """Get current conversation context for query enhancement."""
        
        return {
            'session_id': self.session_id,
            'emotional_state': self.current_emotional_state,
            'decision_stage': self.decision_stage,
            'primary_interests': self.primary_interests,
            'recent_topics': list(self.conversation_path[-5:]),  # Last 5 concepts
            'context_weights': dict(sorted(self.context_weights.items(), 
                                         key=lambda x: x[1], reverse=True)[:10]),  # Top 10 weights
            'turn_count': len(self.turns),
            'session_duration_minutes': (datetime.now() - self.start_time).total_seconds() / 60
        }
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get a summary of the conversation session."""
        
        if not self.turns:
            return {'status': 'empty_session'}
        
        # Analyze conversation patterns
        intents = [turn.intent for turn in self.turns]
        emotions = [turn.emotional_state for turn in self.turns if turn.emotional_state != "neutral"]
        departments_mentioned = []
        for turn in self.turns:
            departments_mentioned.extend(turn.detected_departments)
        
        return {
            'session_id': self.session_id,
            'start_time': self.start_time.isoformat(),
            'total_turns': len(self.turns),
            'duration_minutes': (datetime.now() - self.start_time).total_seconds() / 60,
            'decision_stage': self.decision_stage,
            'emotional_journey': emotions,
            'main_intents': list(set(intents)),
            'departments_discussed': list(set(departments_mentioned)),
            'primary_interests': self.primary_interests,
            'conversation_path': self.conversation_path,
            'final_emotional_state': self.current_emotional_state
        }
    
    def get_missing_information(self, knowledge_graph) -> List[str]:
        """Identify important information gaps in the conversation."""
        
        missing_topics = []
        
        # If user is interested in specific departments, check for missing career info
        mentioned_departments = []
        for turn in self.turns:
            mentioned_departments.extend(turn.detected_departments)
        
        if mentioned_departments:
            # Check if career prospects were discussed
            career_discussed = any('career' in turn.detected_concepts or 
                                 'job' in turn.detected_concepts or
                                 'salary' in turn.detected_concepts
                                 for turn in self.turns)
            
            if not career_discussed:
                missing_topics.append("career_prospects")
            
            # Check if practical/theory balance was discussed for BCIT
            if 'BCIT' in mentioned_departments:
                theory_discussed = any('theory' in turn.detected_concepts or
                                     'practical' in turn.detected_concepts
                                     for turn in self.turns)
                if not theory_discussed:
                    missing_topics.append("theory_practice_balance")
        
        # If user shows anxiety, check if reassuring information was provided
        if self.current_emotional_state in ['worried', 'anxious']:
            reassurance_provided = any('confidence' in turn.response_concepts or
                                     'success' in turn.response_concepts
                                     for turn in self.turns)
            if not reassurance_provided:
                missing_topics.append("reassurance")
        
        return missing_topics
    
    def should_provide_conclusion(self) -> bool:
        """Determine if user might benefit from conclusive guidance."""
        
        # Provide conclusion if:
        # 1. Multiple turns with comparison intent
        # 2. Decision stage reached
        # 3. Anxiety/worry present
        # 4. Multiple departments compared
        
        comparison_turns = sum(1 for turn in self.turns if turn.intent == "comparison")
        anxiety_present = self.current_emotional_state in ['worried', 'anxious', 'confused']
        multiple_departments = len(set(dept for turn in self.turns for dept in turn.detected_departments)) > 1
        
        return (comparison_turns >= 2 or 
                self.decision_stage == "decision" or
                (anxiety_present and len(self.turns) >= 2) or
                multiple_departments)
    
    def get_conversation_metrics(self) -> Dict[str, Any]:
        """Get metrics about conversation quality and progression."""
        
        if not self.turns:
            return {'status': 'no_data'}
        
        # Calculate engagement metrics
        avg_query_length = sum(len(turn.user_query.split()) for turn in self.turns) / len(self.turns)
        
        # Track emotional progression
        emotional_progression = [turn.emotional_state for turn in self.turns]
        
        # Track concept diversity
        all_concepts = set()
        for turn in self.turns:
            all_concepts.update(turn.detected_concepts)
        
        return {
            'engagement_score': min(len(self.turns) * 0.2, 1.0),  # Cap at 1.0
            'avg_query_length': avg_query_length,
            'concept_diversity': len(all_concepts),
            'emotional_stability': len(set(emotional_progression)),
            'decision_progression': self.decision_stage,
            'information_coverage': len(self.asked_topics)
        }