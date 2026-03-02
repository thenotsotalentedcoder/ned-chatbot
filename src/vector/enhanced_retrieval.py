"""
Graph-enhanced retrieval system for CSIT RAG.
Combines FAISS vector search with knowledge graph context.
"""

import logging
import re
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.documents import Document
import numpy as np
from src.utils.fuzzy_matcher import get_fuzzy_matcher

logger = logging.getLogger(__name__)

class GraphEnhancedRetriever:
    """Retriever that combines FAISS vector search with graph-based context weighting."""
    
    def __init__(self,
                 faiss_manager,
                 knowledge_graph,
                 context_weighter,
                 embedding_manager):

        self.faiss_manager = faiss_manager
        self.knowledge_graph = knowledge_graph
        self.context_weighter = context_weighter
        self.embedding_manager = embedding_manager

        # Configuration
        self.base_search_k = 15  # Search more documents initially
        self.final_k = 5  # Return top K after reranking
        self.context_weight = 0.4  # Weight for context vs similarity
        self.similarity_weight = 0.6  # Weight for vector similarity

        # Fuzzy matching for names
        self.fuzzy_matcher = get_fuzzy_matcher(threshold=65.0)  # Lower threshold for more matches
        self._faculty_names_cache = None
    
    def retrieve(self,
                query: str,
                processed_query,
                conversation_session,
                k: int = 5,
                metadata_filter: Optional[Dict[str, Any]] = None) -> List[Tuple[Document, float, Dict[str, Any]]]:
        """
        Retrieve documents using graph-enhanced approach.

        Returns:
            List of (Document, combined_score, explanation) tuples
        """

        try:
            logger.info(f"Starting graph-enhanced retrieval for query: {query[:100]}...")

            # 🔹 STEP 0: Apply fuzzy matching for faculty queries
            enhanced_query = query
            if processed_query.detected_intent == 'faculty_info':
                enhanced_query = self._apply_fuzzy_matching(query)
                logger.info(f"Applied fuzzy matching: '{query}' -> '{enhanced_query}'")

            # 🔹 STEP 0.5: KEYWORD-BASED DOCUMENT RETRIEVAL
            # Get documents that contain exact keywords from query (critical for accuracy)
            keyword_matched_docs = self._get_keyword_matched_documents(query)
            if keyword_matched_docs:
                logger.info(f"🔑 Found {len(keyword_matched_docs)} documents via keyword matching")

            # 🔹 SMART METADATA FILTERING based on query intent
            if metadata_filter is None:
                metadata_filter = {}

            # If academic query, filter to academic category ONLY
            if processed_query.detected_intent == 'academic_info':
                metadata_filter['category'] = 'academics'
                logger.info("🎓 Academic query detected - filtering to category='academics'")

                # If specific departments mentioned, filter by those
                if processed_query.detected_departments:
                    # Add department filter to metadata_filter
                    metadata_filter['departments'] = processed_query.detected_departments
                    logger.info(f"📚 Filtering to departments: {processed_query.detected_departments}")

                # 🔹 NEW: If specific specializations mentioned, filter by those
                # BUT: If empty list (meaning user asked about 3rd/4th year without specifying),
                # DON'T filter - let them see all options
                if processed_query.detected_specializations:
                    metadata_filter['specialization'] = processed_query.detected_specializations
                    logger.info(f"🎯 Filtering to specializations: {processed_query.detected_specializations}")
                else:
                    # No specialization filter - increase retrieval to get ALL specialization tracks
                    self.base_search_k = 25  # Increase to get AI, Data Science, Cyber, Gaming, General
                    logger.info(f"📚 No specialization filter - increased retrieval to show all tracks")

            # If faculty query, filter to faculty category
            elif processed_query.detected_intent == 'faculty_info':
                metadata_filter['category'] = 'faculty'
                logger.info("👨‍🏫 Faculty query detected - filtering to category='faculty'")

                # Check if this is a comprehensive faculty listing query
                # (vs asking about a specific person)
                comprehensive_patterns = [
                    'all faculty', 'faculty members', 'list of faculty', 'who are',
                    'faculty list', 'tell me about faculty', 'csit faculty',
                    'department faculty', 'faculty at', 'faculty in'
                ]
                is_comprehensive = any(pattern in query.lower() for pattern in comprehensive_patterns)

                if is_comprehensive:
                    # For comprehensive queries, retrieve MORE documents
                    # to ensure we get the main listing + individual profiles
                    self.base_search_k = 20  # Temporarily increase
                    logger.info("📋 Comprehensive faculty query - increased retrieval to 20 docs")

            # If achievements/alumni query, filter to achievements category (handle both spellings)
            elif processed_query.detected_intent == 'achievements':
                # Note: Some files have "acheivements" (misspelled), others "achievements"
                # We'll search without filtering but boost achievements documents
                logger.info("🏆 Achievements/Alumni query detected - will prioritize achievements category")
                self.base_search_k = 20  # Increase to get more results including achievements

            # Step 1: Generate query embedding (use enhanced query for faculty)
            query_for_embedding = enhanced_query if processed_query.detected_intent == 'faculty_info' else processed_query.enhanced_query
            query_embedding = self.embedding_manager.embed_query(query_for_embedding)
            if query_embedding.size == 0:
                logger.error("Failed to generate query embedding")
                return []

            # Step 2: Initial vector search (with smart filtering)
            initial_results = self.faiss_manager.search(
                query_embedding,
                k=self.base_search_k,
                metadata_filter=metadata_filter
            )

            # Reset base_search_k after use
            if processed_query.detected_intent == 'faculty_info':
                self.base_search_k = 15  # Reset to default

            # 🔹 STEP 2.1: MERGE keyword-matched documents with vector search results
            # This ensures critical keyword matches are ALWAYS included
            if keyword_matched_docs:
                existing_chunk_ids = {doc.metadata.get('chunk_id') for doc, _ in initial_results}
                for doc in keyword_matched_docs:
                    if doc.metadata.get('chunk_id') not in existing_chunk_ids:
                        # Add with high score (low distance) to prioritize keyword matches
                        initial_results.insert(0, (doc, 0.3))  # Very high priority
                        logger.info(f"🔑 Force-included keyword-matched doc: {doc.metadata.get('title', 'Unknown')[:50]}")

            if not initial_results:
                logger.warning("No initial vector search results found")
                return []

            # 🔹 STEP 2.5: For comprehensive faculty queries, ensure main faculty listing is included
            if processed_query.detected_intent == 'faculty_info':
                comprehensive_patterns = [
                    'all faculty', 'faculty members', 'list of faculty', 'who are',
                    'faculty list', 'tell me about faculty', 'csit faculty',
                    'department faculty', 'faculty at', 'faculty in'
                ]
                is_comprehensive = any(pattern in query.lower() for pattern in comprehensive_patterns)

                if is_comprehensive:
                    # Check if main faculty listing (chunk_id: "faculty_listing_cct_neduet") is in results
                    chunk_ids = [doc.metadata.get('chunk_id') for doc, _ in initial_results]

                    if "faculty_listing_cct_neduet" not in chunk_ids:
                        # Force include the main faculty listing document
                        all_docs = self.faiss_manager.get_all_documents()
                        for doc in all_docs:
                            if doc.metadata.get('chunk_id') == "faculty_listing_cct_neduet":
                                # Add it with a high score (low distance) to ensure it's included
                                initial_results.insert(0, (doc, 0.5))  # Insert at beginning with good score
                                logger.info("📋 Force-included main faculty listing document for comprehensive query")
                                break

            # 🔹 STEP 2.6: For comprehensive student clubs queries, ensure main 7 active clubs are included
            if processed_query.detected_intent == 'student_activities':
                comprehensive_club_patterns = [
                    'student clubs', 'what clubs', 'all clubs', 'clubs at', 'clubs in',
                    'tell me about clubs', 'list of clubs', 'csit clubs', 'department clubs'
                ]
                is_comprehensive_clubs = any(pattern in query.lower() for pattern in comprehensive_club_patterns)

                if is_comprehensive_clubs:
                    # Ensure all 7 main active clubs are in results
                    main_active_clubs = [
                        "koderz_club",  # Priority 1 - Main coding club
                        "cybersents_club_overview",  # Priority 2 - Cybersecurity
                        "ai_alliance",  # Priority 3 - AI
                        "data_insight_student_club",  # Priority 4 - Data Science
                        "csit_gameverse_club",  # Priority 5 - Gaming & Animation
                        "ledger_league",  # Priority 6 - Blockchain
                        "qubit_qrew"  # Priority 7 - Quantum Technologies
                    ]

                    chunk_ids = [doc.metadata.get('chunk_id') for doc, _ in initial_results]
                    all_docs = self.faiss_manager.get_all_documents()

                    # Force include any missing main clubs
                    for club_id in main_active_clubs:
                        if club_id not in chunk_ids:
                            for doc in all_docs:
                                if doc.metadata.get('chunk_id') == club_id:
                                    initial_results.append((doc, 0.5))  # Add with good score
                                    logger.info(f"🎯 Force-included {club_id} for comprehensive clubs query")
                                    break

            # 🔹 STEP 2.8: For events queries, ensure major events are included
            if processed_query.detected_intent == 'events':
                # Check if this is a general events query (not specific event)
                general_event_patterns = [
                    'events', 'activities', 'what.*happen', 'upcoming',
                    'csit events', 'department events'
                ]
                is_general_events = any(re.search(pattern, query.lower()) for pattern in general_event_patterns)

                if is_general_events:
                    # Ensure major events are included
                    major_events = [
                        "techfest_fall_25",      # Latest TechFest
                        "sports_fest_csit_2025", # SportsFest
                        # ICONICS is in i_event.md, not separate file
                    ]

                    chunk_ids = [doc.metadata.get('chunk_id') for doc, _ in initial_results]
                    all_docs = self.faiss_manager.get_all_documents()

                    for event_id in major_events:
                        if event_id not in chunk_ids:
                            for doc in all_docs:
                                if doc.metadata.get('chunk_id') == event_id:
                                    initial_results.insert(0, (doc, 0.4))  # High priority
                                    logger.info(f"📅 Force-included major event: {event_id}")
                                    break

            # Step 3: Extract concepts from all candidate documents
            candidate_concepts = self._extract_document_concepts(initial_results)
            
            # Step 4: Calculate context weights using graph
            context_weights = self.context_weighter.calculate_context_weights(
                query_concepts=processed_query.extracted_concepts,
                conversation_session=conversation_session,
                all_document_concepts=candidate_concepts
            )
            
            # Step 5: Rerank results using combined scoring
            enhanced_results = self._rerank_with_context(
                initial_results,
                context_weights,
                processed_query,
                conversation_session
            )
            
            # Step 6: Apply event-specific sorting and filtering
            if processed_query.detected_intent == 'events':
                enhanced_results = self._sort_events_by_importance_and_recency(enhanced_results)
                logger.info("📅 Sorted events by importance and recency")

            # Step 6.25: BOOST documents that contain exact query keywords (highest priority)
            # This ensures that if user asks "what is iconics", ICONICS docs come first
            enhanced_results = self._boost_exact_keyword_matches(enhanced_results, query)

            # Step 6.5: Apply student clubs sorting and filtering
            if processed_query.detected_intent == 'student_activities':
                enhanced_results = self._sort_student_clubs_by_priority(enhanced_results)
                logger.info("🎯 Sorted student clubs by priority")

            # Step 7: Apply final filtering and return top K
            # For comprehensive faculty queries, return more results
            if processed_query.detected_intent == 'faculty_info':
                comprehensive_patterns = ['all faculty', 'faculty members', 'list of', 'who are', 'faculty list', 'tell me about faculty']
                is_comprehensive = any(pattern in query.lower() for pattern in comprehensive_patterns)
                if is_comprehensive:
                    # Return top 10 for comprehensive faculty queries (instead of 5)
                    final_results = enhanced_results[:min(10, len(enhanced_results))]
                    logger.info(f"📋 Comprehensive faculty query - returning {len(final_results)} results for complete listing")
                else:
                    final_results = enhanced_results[:k]
            # For comprehensive student clubs queries, return more results
            elif processed_query.detected_intent == 'student_activities':
                comprehensive_club_patterns = ['student clubs', 'what clubs', 'all clubs', 'clubs at', 'list of clubs']
                is_comprehensive_clubs = any(pattern in query.lower() for pattern in comprehensive_club_patterns)
                if is_comprehensive_clubs:
                    # Return top 10 for comprehensive clubs queries (7 main clubs + competitions)
                    final_results = enhanced_results[:min(10, len(enhanced_results))]
                    logger.info(f"🎯 Comprehensive clubs query - returning {len(final_results)} results for all main clubs")
                else:
                    final_results = enhanced_results[:k]
            # For academic queries without specialization, return more results to cover all tracks
            elif processed_query.detected_intent == 'academic_info' and not processed_query.detected_specializations:
                # Return top 10 to include all specialization tracks (AI, DS, Cyber, Gaming, General)
                final_results = enhanced_results[:min(10, len(enhanced_results))]
                logger.info(f"📚 Multi-track academic query - returning {len(final_results)} results for all specializations")
            # For achievements queries, return more results
            elif processed_query.detected_intent == 'achievements':
                final_results = enhanced_results[:min(10, len(enhanced_results))]
                logger.info(f"🏆 Achievements query - returning {len(final_results)} results")
            else:
                final_results = enhanced_results[:k]

            logger.info(f"Retrieved {len(final_results)} documents with graph enhancement")
            return final_results
            
        except Exception as e:
            logger.error(f"Error in graph-enhanced retrieval: {e}")
            return []
    
    def _extract_document_concepts(self, search_results: List[Tuple[Document, float]]) -> List[str]:
        """Extract all concepts from candidate documents."""
        
        concepts = set()
        
        for document, _ in search_results:
            metadata = document.metadata
            
            # Extract from metadata
            if 'extracted_concepts' in metadata:
                concepts.update(metadata['extracted_concepts'])
            
            if 'topics' in metadata:
                topics = metadata['topics']
                if isinstance(topics, list):
                    concepts.update(topics)
            
            if 'departments' in metadata:
                departments = metadata['departments']
                if isinstance(departments, list):
                    concepts.update(departments)
            
            # Extract from content (simple approach)
            content_concepts = self._simple_concept_extraction(document.page_content)
            concepts.update(content_concepts)
        
        return list(concepts)
    
    def _simple_concept_extraction(self, content: str) -> List[str]:
        """Simple concept extraction from document content."""
        
        concepts = []
        content_lower = content.lower()
        
        # Key concepts to look for
        concept_keywords = [
            'bcit', 'se', 'cis', 'software engineering', 'computer science',
            'career', 'job', 'salary', 'employment', 'company',
            'theory', 'theoretical', 'practical', 'hands-on',
            'curriculum', 'course', 'lab', 'project',
            'admission', 'merit', 'requirement',
            'anxiety', 'worry', 'confidence', 'concern'
        ]
        
        for keyword in concept_keywords:
            if keyword in content_lower:
                concepts.append(keyword)
        
        return concepts
    
    def _rerank_with_context(self,
                           initial_results: List[Tuple[Document, float]],
                           context_weights: Dict[str, float],
                           processed_query,
                           conversation_session) -> List[Tuple[Document, float, Dict[str, Any]]]:
        """Rerank initial results using graph-based context."""
        
        enhanced_results = []
        
        for document, similarity_distance in initial_results:
            
            # Calculate context relevance score
            context_score = self._calculate_document_context_score(
                document, context_weights, processed_query
            )
            
            # Convert FAISS distance to similarity (lower distance = higher similarity)
            # Normalize to 0-1 range
            similarity_score = 1.0 / (1.0 + similarity_distance)
            
            # Combine scores
            combined_score = (
                self.similarity_weight * similarity_score +
                self.context_weight * context_score
            )
            
            # Create explanation
            explanation = {
                'similarity_score': similarity_score,
                'similarity_distance': similarity_distance,
                'context_score': context_score,
                'combined_score': combined_score,
                'contributing_concepts': self._get_contributing_concepts(document, context_weights),
                'emotional_relevance': self._check_emotional_relevance(document, processed_query),
                'conversation_relevance': self._check_conversation_relevance(document, conversation_session)
            }
            
            enhanced_results.append((document, combined_score, explanation))
        
        # Sort by combined score (higher is better)
        enhanced_results.sort(key=lambda x: x[1], reverse=True)
        
        return enhanced_results
    
    def _calculate_document_context_score(self,
                                        document: Document,
                                        context_weights: Dict[str, float],
                                        processed_query) -> float:
        """Calculate context relevance score for a document."""
        
        # Extract document concepts
        doc_concepts = self._get_document_concepts(document)
        
        if not doc_concepts or not context_weights:
            return 0.0
        
        # Calculate weighted relevance
        total_weight = 0.0
        matched_concepts = 0
        
        for concept in doc_concepts:
            if concept in context_weights:
                total_weight += context_weights[concept]
                matched_concepts += 1
        
        # Average weight with coverage penalty
        if matched_concepts == 0:
            return 0.0
        
        avg_weight = total_weight / matched_concepts
        
        # Apply coverage boost (more matched concepts = higher score)
        coverage_ratio = matched_concepts / len(doc_concepts)
        coverage_boost = 0.8 + (0.4 * coverage_ratio)  # 0.8 to 1.2 range
        
        context_score = avg_weight * coverage_boost
        
        # Additional scoring factors
        
        # Boost for department match
        query_departments = processed_query.detected_departments
        doc_departments = document.metadata.get('departments', [])
        if query_departments and doc_departments:
            if any(dept in doc_departments for dept in query_departments):
                context_score += 0.2
        
        # Boost for emotional context match
        query_emotions = processed_query.detected_emotions
        doc_emotional_context = document.metadata.get('emotional_context', '')
        if 'worried' in query_emotions or 'anxious' in query_emotions:
            if doc_emotional_context == 'reassuring':
                context_score += 0.3
        
        return min(context_score, 1.0)  # Cap at 1.0
    
    def _get_document_concepts(self, document: Document) -> List[str]:
        """Extract all concepts from a document."""
        
        concepts = []
        metadata = document.metadata
        
        # From metadata
        if 'extracted_concepts' in metadata:
            concepts.extend(metadata['extracted_concepts'])
        
        if 'topics' in metadata:
            topics = metadata['topics']
            if isinstance(topics, list):
                concepts.extend(topics)
        
        if 'departments' in metadata:
            departments = metadata['departments']
            if isinstance(departments, list):
                concepts.extend(departments)
        
        # From category and subcategory
        if 'category' in metadata:
            concepts.append(metadata['category'])
        
        if 'subcategory' in metadata:
            concepts.append(metadata['subcategory'])
        
        # From content
        content_concepts = self._simple_concept_extraction(document.page_content)
        concepts.extend(content_concepts)
        
        return list(set(concepts))  # Remove duplicates
    
    def _get_contributing_concepts(self, document: Document, context_weights: Dict[str, float]) -> List[Tuple[str, float]]:
        """Get concepts that contributed to the document's context score."""
        
        doc_concepts = self._get_document_concepts(document)
        contributing = []
        
        for concept in doc_concepts:
            if concept in context_weights and context_weights[concept] > 0.1:
                contributing.append((concept, context_weights[concept]))
        
        # Sort by weight
        contributing.sort(key=lambda x: x[1], reverse=True)
        return contributing[:5]  # Top 5 contributing concepts
    
    def _check_emotional_relevance(self, document: Document, processed_query) -> Dict[str, Any]:
        """Check emotional relevance of document to query."""
        
        query_emotions = processed_query.detected_emotions
        doc_emotional_context = document.metadata.get('emotional_context', '')
        
        relevance = {
            'query_emotions': query_emotions,
            'document_emotional_context': doc_emotional_context,
            'is_relevant': False,
            'relevance_type': None
        }
        
        # Check for emotional matches
        if 'worried' in query_emotions or 'anxious' in query_emotions:
            if doc_emotional_context in ['reassuring', 'supportive']:
                relevance['is_relevant'] = True
                relevance['relevance_type'] = 'reassuring_for_anxiety'
        
        elif 'curious' in query_emotions:
            if doc_emotional_context in ['informative', 'detailed']:
                relevance['is_relevant'] = True
                relevance['relevance_type'] = 'informative_for_curiosity'
        
        elif 'confused' in query_emotions:
            if doc_emotional_context in ['clarifying', 'comparative']:
                relevance['is_relevant'] = True
                relevance['relevance_type'] = 'clarifying_for_confusion'
        
        return relevance
    
    def _check_conversation_relevance(self, document: Document, conversation_session) -> Dict[str, Any]:
        """Check how relevant document is to conversation flow."""
        
        conv_context = conversation_session.get_current_context()
        
        relevance = {
            'matches_primary_interests': False,
            'continues_recent_topics': False,
            'addresses_decision_stage': False,
            'fills_information_gap': False
        }
        
        doc_concepts = self._get_document_concepts(document)
        
        # Check against primary interests
        primary_interests = conv_context.get('primary_interests', [])
        if any(interest in doc_concepts for interest in primary_interests):
            relevance['matches_primary_interests'] = True
        
        # Check against recent topics
        recent_topics = conv_context.get('recent_topics', [])
        if any(topic in doc_concepts for topic in recent_topics):
            relevance['continues_recent_topics'] = True
        
        # Check decision stage relevance
        decision_stage = conv_context.get('decision_stage', 'exploration')
        doc_category = document.metadata.get('category', '')
        
        if decision_stage == 'comparison' and doc_category == 'comparisons':
            relevance['addresses_decision_stage'] = True
        elif decision_stage == 'decision' and doc_category in ['career_outcomes', 'student_concerns']:
            relevance['addresses_decision_stage'] = True
        
        # Check for information gaps
        missing_info = conversation_session.get_missing_information(self.knowledge_graph)
        if any(missing in doc_concepts for missing in missing_info):
            relevance['fills_information_gap'] = True
        
        return relevance
    
    def get_retrieval_explanation(self,
                                results: List[Tuple[Document, float, Dict[str, Any]]],
                                processed_query,
                                conversation_session) -> Dict[str, Any]:
        """Generate explanation of retrieval decisions."""
        
        if not results:
            return {'status': 'no_results'}
        
        conv_context = conversation_session.get_current_context()
        
        explanation = {
            'total_results': len(results),
            'query_analysis': {
                'intent': processed_query.detected_intent,
                'departments': processed_query.detected_departments,
                'emotions': processed_query.detected_emotions,
                'concepts': processed_query.extracted_concepts
            },
            'conversation_context': {
                'emotional_state': conv_context.get('emotional_state'),
                'decision_stage': conv_context.get('decision_stage'),
                'primary_interests': conv_context.get('primary_interests', [])[:3]
            },
            'top_results_analysis': [],
            'scoring_weights': {
                'similarity_weight': self.similarity_weight,
                'context_weight': self.context_weight
            }
        }
        
        # Analyze top 3 results
        for i, (document, score, doc_explanation) in enumerate(results[:3]):
            result_analysis = {
                'rank': i + 1,
                'title': document.metadata.get('title', 'Untitled'),
                'category': document.metadata.get('category', 'unknown'),
                'combined_score': round(score, 3),
                'similarity_score': round(doc_explanation['similarity_score'], 3),
                'context_score': round(doc_explanation['context_score'], 3),
                'key_contributing_concepts': [concept for concept, _ in doc_explanation['contributing_concepts'][:3]],
                'emotional_relevance': doc_explanation['emotional_relevance']['is_relevant'],
                'conversation_relevance': any(doc_explanation['conversation_relevance'].values())
            }
            explanation['top_results_analysis'].append(result_analysis)
        
        return explanation

    def _apply_fuzzy_matching(self, query: str) -> str:
        """
        Apply fuzzy matching to expand faculty names in query.
        E.g., "Dr. Mubashir" -> "Dr. Mubashir Prof. Dr. Muhammad Mubashir Khan"
        """
        try:
            # Get faculty names from knowledge base
            faculty_names = self._get_faculty_names()

            if not faculty_names:
                return query

            # Use fuzzy matcher to expand query
            expanded_query = self.fuzzy_matcher.expand_query_with_matches(query, faculty_names)

            return expanded_query

        except Exception as e:
            logger.error(f"Error applying fuzzy matching: {e}")
            return query

    def _get_faculty_names(self) -> List[str]:
        """
        Extract all faculty names from the knowledge base.
        Caches results for performance.
        """
        if self._faculty_names_cache is not None:
            return self._faculty_names_cache

        try:
            faculty_names = []

            # Get all documents from FAISS
            all_docs = self.faiss_manager.get_all_documents()

            for doc in all_docs:
                metadata = doc.metadata
                category = metadata.get('category', '')

                # Look for faculty documents
                if category == 'faculty':
                    content = doc.page_content

                    # Extract faculty names from content
                    # Look for patterns like "**Prof. Dr. Name**" or "**Dr. Name**"
                    import re
                    name_patterns = [
                        r'\*\*([^*]+)\.\*\*',  # **Name.**
                        r'\*\*([^*]+Dr\.[^*]+)\*\*',  # **Title Dr. Name**
                        r'Prof\.\s+Dr\.\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)',  # Prof. Dr. Full Name
                        r'Dr\.\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)',  # Dr. Full Name
                        r'Engr\.\s+Dr\.\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)',  # Engr. Dr. Full Name
                    ]

                    for pattern in name_patterns:
                        matches = re.findall(pattern, content)
                        for match in matches:
                            # Clean the name
                            name = match.strip().rstrip('.')
                            if len(name) > 5 and name not in faculty_names:  # Filter out short strings
                                faculty_names.append(name)

            # Cache the results
            self._faculty_names_cache = list(set(faculty_names))

            logger.info(f"Extracted {len(self._faculty_names_cache)} faculty names from knowledge base")

            return self._faculty_names_cache

        except Exception as e:
            logger.error(f"Error extracting faculty names: {e}")
            return []

    def _sort_events_by_importance_and_recency(self, results: List[Tuple[Document, float, Dict]]) -> List[Tuple[Document, float, Dict]]:
        """
        Sort event documents by importance and recency.

        Priority Order:
        1. Major events (TechFest, ICONICS, SportsFest, Alumni Reunion) - Latest first
        2. Other events - Latest first

        Args:
            results: List of (document, score, explanation) tuples

        Returns:
            Sorted list with major recent events first
        """
        import re
        from datetime import datetime

        def get_event_priority(doc: Document) -> Tuple[int, str]:
            """
            Return (priority_level, date_string) for sorting.
            Lower priority number = higher importance
            Later date = more recent
            """
            metadata = doc.metadata
            subcategory = metadata.get('subcategory', '').lower()
            chunk_id = metadata.get('chunk_id', '').lower()
            title = metadata.get('title', '').lower()

            # Extract year from various metadata fields
            date_str = "2000-01-01"  # Default old date

            # Try to extract from data_freshness
            if 'data_freshness' in metadata:
                date_str = metadata['data_freshness']
            # Try to extract from chunk_id or title
            else:
                year_match = re.search(r'20\d{2}', chunk_id + ' ' + title)
                if year_match:
                    year = year_match.group()
                    # Try to extract month
                    month = "01"
                    if 'fall' in chunk_id or 'fall' in title:
                        month = "10"  # Fall = October
                    elif 'spring' in chunk_id or 'spring' in title:
                        month = "03"  # Spring = March
                    date_str = f"{year}-{month}-01"

            # Check content for keyword matching
            content_lower = doc.page_content.lower()[:1000]  # Check first 1000 chars

            # Determine priority level
            # Priority 1: TechFest (most important, happens twice a year)
            if 'techfest' in subcategory or 'techfest' in chunk_id or 'tech_fest' in subcategory:
                return (1, date_str)

            # Priority 2: ICONICS (major international conference)
            elif 'iconics' in chunk_id or 'iconics' in title or 'iconics' in content_lower:
                return (2, date_str)

            # Priority 3: SportsFest (department-wide event)
            elif 'sports' in subcategory or 'sportsfest' in chunk_id or 's_fest' in chunk_id:
                return (3, date_str)

            # Priority 4: Alumni Reunion (new major event)
            elif 'alumni reunion' in title.lower() or 'alumni reunion' in content_lower:
                return (4, date_str)

            # Priority 5: Other events
            else:
                return (5, date_str)

        # Add priority and date to each result
        results_with_priority = []
        for doc, score, explanation in results:
            priority, date_str = get_event_priority(doc)
            results_with_priority.append((doc, score, explanation, priority, date_str))

        # Sort by: 1) Priority (lower = higher), 2) Date (newer = higher), 3) Original score
        results_with_priority.sort(
            key=lambda x: (x[3], x[4], -x[1]),  # priority asc, date asc, score desc
            reverse=False  # Lower priority number comes first
        )

        # But we want NEWER dates first, so let's fix this
        results_with_priority.sort(
            key=lambda x: (x[3], x[4]),  # priority asc, date desc (we'll reverse date)
            reverse=False
        )

        # Actually, let me redo this more carefully
        # Group by priority
        priority_groups = {}
        for doc, score, explanation, priority, date_str in results_with_priority:
            if priority not in priority_groups:
                priority_groups[priority] = []
            priority_groups[priority].append((doc, score, explanation, date_str))

        # Sort each priority group by date (newest first) and then by score
        sorted_results = []
        for priority in sorted(priority_groups.keys()):
            group = priority_groups[priority]
            # Sort by date DESC (newest first), then by score DESC (highest first)
            group.sort(key=lambda x: (x[3], x[1]), reverse=True)
            # Add to final results (without priority and date)
            sorted_results.extend([(doc, score, explanation) for doc, score, explanation, _ in group])

        logger.info(f"📅 Event sorting applied - prioritized {len(sorted_results)} events")
        return sorted_results

    def _sort_student_clubs_by_priority(self, results: List[Tuple[Document, float, Dict]]) -> List[Tuple[Document, float, Dict]]:
        """
        Sort student clubs by priority.

        Priority Order:
        1. Koderz Club (Main coding club - Priority 1)
        2. CyberSENTS (Cybersecurity - Priority 2)
        3. AI Alliance (AI - Priority 3)
        4. Data Insight (Data Science - Priority 4)
        5. Gameverse (Gaming & Animation - Priority 5)
        6. Ledger League (Blockchain - Priority 6)
        7. Qubits Qrew (Quantum Technologies - Priority 7)
        8. Other clubs/competitions (WebKode, MLSA - Priority 8+)

        Args:
            results: List of (document, score, explanation) tuples

        Returns:
            Sorted list with main active clubs first in priority order
        """

        def get_club_priority(doc: Document) -> int:
            """
            Return priority level for sorting.
            Lower number = higher priority
            """
            chunk_id = doc.metadata.get('chunk_id', '').lower()
            title = doc.metadata.get('title', '').lower()

            # Priority 1: Koderz Club (main coding club)
            if 'koderz_club' in chunk_id or chunk_id == 'koderz_club':
                return 1

            # Priority 2: CyberSENTS (cybersecurity)
            elif 'cybersents_club' in chunk_id or 'cybersents' in chunk_id:
                return 2

            # Priority 3: AI Alliance
            elif 'ai_alliance' in chunk_id or chunk_id == 'ai_alliance':
                return 3

            # Priority 4: Data Insight (Data Science)
            elif 'data_insight' in chunk_id:
                return 4

            # Priority 5: Gameverse (Gaming & Animation)
            elif 'gameverse' in chunk_id:
                return 5

            # Priority 6: Ledger League (Blockchain)
            elif 'ledger_league' in chunk_id or 'ledger' in chunk_id:
                return 6

            # Priority 7: Qubits Qrew (Quantum)
            elif 'qubit' in chunk_id or 'qrew' in chunk_id:
                return 7

            # Priority 8: WebKode (competition by Koderz Club)
            elif 'webkode' in chunk_id or 'web_kode' in chunk_id:
                return 8

            # Priority 9: MLSA (inactive club)
            elif 'mlsa' in chunk_id:
                return 9

            # Priority 10: Other competitions/events
            elif 'koderz_kombat' in chunk_id or 'kombat' in chunk_id:
                return 10

            # Priority 99: Other
            else:
                return 99

        # Add priority to each result
        results_with_priority = []
        for doc, score, explanation in results:
            priority = get_club_priority(doc)
            results_with_priority.append((doc, score, explanation, priority))

        # Sort by: 1) Priority (lower = higher), 2) Original score (higher = better)
        results_with_priority.sort(key=lambda x: (x[3], -x[1]))

        # Remove priority from tuples
        sorted_results = [(doc, score, explanation) for doc, score, explanation, _ in results_with_priority]

        logger.info(f"🎯 Student clubs sorting applied - prioritized {len(sorted_results)} clubs")
        return sorted_results

    def _boost_exact_keyword_matches(self, results: List[Tuple[Document, float, Dict]], query: str) -> List[Tuple[Document, float, Dict]]:
        """
        Boost documents that contain exact keywords from the query to the TOP of results.
        This ensures that if user asks "what is iconics", ICONICS docs come first, not TechFest.
        """
        query_lower = query.lower()

        # Extract key terms from query (ignore common words)
        stop_words = {'what', 'is', 'the', 'a', 'an', 'about', 'tell', 'me', 'can', 'you', 'give', 'info', 'information'}
        query_terms = [word for word in query_lower.split() if word not in stop_words and len(word) > 2]

        if not query_terms:
            return results

        # Separate exact matches from others
        exact_matches = []
        other_results = []

        for doc, score, explanation in results:
            doc_content_lower = doc.page_content.lower()
            doc_title_lower = doc.metadata.get('title', '').lower()
            doc_chunk_id = doc.metadata.get('chunk_id', '').lower()

            # Check if document contains any of the key query terms
            has_exact_match = False
            for term in query_terms:
                if (term in doc_title_lower or
                    term in doc_chunk_id or
                    term in doc_content_lower[:2000]):  # Check first 2000 chars
                    has_exact_match = True
                    break

            if has_exact_match:
                # Boost score significantly
                boosted_score = score * 1.5  # Increase score by 50%
                exact_matches.append((doc, boosted_score, explanation))
            else:
                other_results.append((doc, score, explanation))

        # Exact matches come first (already sorted by score within each group)
        if exact_matches:
            logger.info(f"🎯 Boosted {len(exact_matches)} documents with exact query keyword matches")

        # Return exact matches first, then others
        return exact_matches + other_results

    def _get_keyword_matched_documents(self, query: str) -> List[Document]:
        """
        Find documents that contain critical keywords from the query.
        This is a BM25-style keyword matching to complement semantic search.

        Critical for:
        - Exact event names (SportsFest, ICONICS, TechFest)
        - Specific faculty names
        - Program names
        - Club names
        """
        import re

        query_lower = query.lower()
        matched_docs = []

        # Define critical keywords and their variations
        critical_keywords = {
            # Events
            'sportsfest': ['sportsfest', 'sports fest', 'sports_fest', 's_fest'],
            'iconics': ['iconics', 'international conference'],
            'techfest': ['techfest', 'tech fest', 'tech_fest'],
            'alumni reunion': ['alumni reunion', 'alumni meet'],

            # Clubs
            'koderz': ['koderz', 'koderz club', 'koderz klub'],
            'cybersents': ['cybersents', 'cyber sents', 'cybersecurity club'],
            'ai alliance': ['ai alliance', 'artificial intelligence club'],
            'data insight': ['data insight', 'data insights', 'data science club'],
            'gameverse': ['gameverse', 'gaming club', 'game verse'],
            'ledger league': ['ledger league', 'blockchain club'],
            'qubits qrew': ['qubits qrew', 'qubit qrew', 'quantum club'],

            # Academic
            'webkode': ['webkode', 'web kode', 'web code'],
            'koderz kombat': ['koderz kombat', 'koders kombat'],

            # Achievements
            'shining stars': ['shining stars', 'alumni', 'notable alumni', 'achievements'],
        }

        # Check which critical keywords are present in query
        matched_keywords = []
        for keyword_group, variations in critical_keywords.items():
            for variation in variations:
                if variation in query_lower:
                    matched_keywords.append(keyword_group)
                    break

        if not matched_keywords:
            return []

        logger.info(f"🔑 Detected critical keywords: {matched_keywords}")

        # Get all documents and check for keyword matches
        all_docs = self.faiss_manager.get_all_documents()

        for doc in all_docs:
            doc_content_lower = doc.page_content.lower()
            doc_title_lower = doc.metadata.get('title', '').lower()
            doc_chunk_id = doc.metadata.get('chunk_id', '').lower()
            search_keywords = doc.metadata.get('search_keywords', [])
            if isinstance(search_keywords, list):
                search_keywords_str = ' '.join(search_keywords).lower()
            else:
                search_keywords_str = str(search_keywords).lower()

            # Check if document contains the matched keywords
            for keyword_group in matched_keywords:
                variations = critical_keywords[keyword_group]
                for variation in variations:
                    # Check in title, chunk_id, content, or search_keywords
                    if (variation in doc_title_lower or
                        variation in doc_chunk_id or
                        variation in search_keywords_str or
                        variation in doc_content_lower[:500]):  # Check first 500 chars

                        if doc not in matched_docs:
                            matched_docs.append(doc)
                            logger.info(f"🔑 Keyword match: '{variation}' found in '{doc.metadata.get('title', 'Unknown')[:40]}'")
                        break

        return matched_docs