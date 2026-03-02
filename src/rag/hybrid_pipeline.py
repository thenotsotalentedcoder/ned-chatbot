"""
Hybrid RAG pipeline combining LangChain, NetworkX graph, and FAISS vector search.
Maintains custom response formatting from master branch.
"""

import logging
import time
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass

# Import hybrid components
from src.langchain_processors import (
    LangChainDocumentProcessor, 
    EmbeddingManager, 
    QueryProcessor
)
from src.graph import (
    KnowledgeGraph, 
    ConversationSession, 
    ContextWeighter
)
from src.vector import (
    FAISSManager, 
    GraphEnhancedRetriever
)
from src.rag.gemini_client import GeminiClient, QueryAnalysis
from src.rag.prompts import (
    get_system_prompt,
    build_response_prompt,
    format_source_attribution,
    get_out_of_scope_response
)
from src.rag.scope_validator import get_scope_validator

logger = logging.getLogger(__name__)

@dataclass
class HybridRAGResponse:
    """Response from hybrid RAG pipeline."""
    response: str
    confidence: float
    processing_time: float
    query_analysis: Dict[str, Any]
    retrieval_explanation: Dict[str, Any]
    sources: List[Dict[str, Any]]
    conversation_context: Dict[str, Any]
    related_questions: List[str]

class HybridRAGPipeline:
    """Main hybrid RAG pipeline orchestrator."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Initialize components
        self.document_processor = None
        self.embedding_manager = None
        self.query_processor = None
        self.scope_validator = None  # NEW
        self.knowledge_graph = None
        self.context_weighter = None
        self.faiss_manager = None
        self.enhanced_retriever = None
        self.gemini_client = None
        
        # Session management
        self.conversation_sessions = {}  # session_id -> ConversationSession
        
        # Performance monitoring
        self.performance_stats = {
            'total_queries': 0,
            'avg_response_time': 0.0,
            'component_times': {}
        }
        
        # Performance caches
        self._template_cache = {}
        self._context_cache = {}
        self._embedding_cache = {}
        
        self._initialize_pipeline()
    
    def _initialize_pipeline(self):
        """Initialize all pipeline components."""
        try:
            logger.info("Initializing Hybrid RAG Pipeline...")
            
            # 1. LangChain processors
            self.document_processor = LangChainDocumentProcessor(
                self.config['knowledge_base']['path']
            )
            
            self.embedding_manager = EmbeddingManager(
                model_name=self.config['embeddings']['model'],
                cache_dir=self.config['embeddings'].get('cache_dir', '.embedding_cache')
            )
            
            self.query_processor = QueryProcessor()

            # Scope validator (NEW)
            self.scope_validator = get_scope_validator()

            # 2. Graph components
            self.knowledge_graph = KnowledgeGraph(
                graph_file=self.config['graph'].get('persist_file')
            )
            
            self.context_weighter = ContextWeighter(
                knowledge_graph=self.knowledge_graph,
                max_graph_distance=self.config['graph'].get('max_distance', 3)
            )
            
            # 3. Vector components
            self.faiss_manager = FAISSManager(
                embedding_dimension=self.embedding_manager.get_embedding_dimension(),
                index_type=self.config['vector']['index_type'],
                persist_directory=self.config['vector']['persist_dir']
            )
            
            self.enhanced_retriever = GraphEnhancedRetriever(
                faiss_manager=self.faiss_manager,
                knowledge_graph=self.knowledge_graph,
                context_weighter=self.context_weighter,
                embedding_manager=self.embedding_manager
            )
            
            # 4. LLM (updated with new SDK)
            self.gemini_client = GeminiClient()
            
            # 5. Load existing index or build new one
            self._initialize_vector_store()
            
            logger.info("Hybrid RAG Pipeline initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing hybrid pipeline: {e}")
            raise
    
    def _initialize_vector_store(self):
        """Initialize or load the vector store."""
        try:
            # Try to load existing index
            if self.faiss_manager.load_index():
                logger.info("Loaded existing FAISS index")
                return
            
            # Build new index from documents
            logger.info("Building new FAISS index...")
            
            # Process documents
            documents = self.document_processor.process_documents()
            if not documents:
                logger.warning("No documents found for indexing")
                return
            
            # Generate embeddings
            texts = [doc.page_content for doc in documents]
            embeddings = self.embedding_manager.embed_texts(texts)
            
            if embeddings.size == 0:
                logger.error("Failed to generate embeddings")
                return
            
            # Add to FAISS index
            self.faiss_manager.add_documents(documents, embeddings)
            
            # Save index
            self.faiss_manager.save_index()
            
            # Save knowledge graph
            if self.config['graph'].get('persist_file'):
                self.knowledge_graph.save_graph(self.config['graph']['persist_file'])
            
            logger.info(f"Built and saved FAISS index with {len(documents)} documents")
            
        except Exception as e:
            logger.error(f"Error initializing vector store: {e}")
            raise
    
    def process_query(self,
                     query: str,
                     session_id: str = "default",
                     metadata_filter: Optional[Dict[str, Any]] = None) -> HybridRAGResponse:
        """Process a query through the hybrid RAG pipeline."""

        start_time = time.time()

        try:
            logger.info(f"Processing query: {query[:100]}...")

            # Step 1: Query processing (LangChain) - with caching
            step_start = time.time()
            conversation_session = self._get_or_create_session(session_id)
            
            # Cache query processing for identical queries
            query_hash = hash(query + str(len(conversation_session.turns)))
            if query_hash in self._context_cache:
                processed_query = self._context_cache[query_hash]
            else:
                processed_query = self.query_processor.process_query(
                    query, conversation_session.turns[-5:] if conversation_session.turns else None
                )
                self._context_cache[query_hash] = processed_query

            self._update_performance_time('query_processing', time.time() - step_start)

            # Step 1.5: Scope validation (NEW - check if query is in CSIT scope)
            scope_result = self.scope_validator.validate_scope(
                query=query,
                intent=processed_query.detected_intent,
                departments=processed_query.detected_departments
            )

            if not scope_result['in_scope']:
                logger.info(f"Out-of-scope query: {scope_result['reason']}")
                return self._create_out_of_scope_response(
                    query=query,
                    reason=scope_result['reason'],
                    response_text=scope_result['response'],
                    processing_time=time.time() - start_time
                )

            # Step 2: Graph-enhanced retrieval
            step_start = time.time()
            retrieval_results = self.enhanced_retriever.retrieve(
                query=query,
                processed_query=processed_query,
                conversation_session=conversation_session,
                k=self.config['retrieval']['top_k'],
                metadata_filter=metadata_filter
            )
            
            retrieval_explanation = self.enhanced_retriever.get_retrieval_explanation(
                retrieval_results, processed_query, conversation_session
            )
            self._update_performance_time('retrieval', time.time() - step_start)
            
            # Step 3: Response generation (Custom formatting)
            step_start = time.time()
            response_data = self._generate_response(
                query, processed_query, retrieval_results, conversation_session
            )
            self._update_performance_time('response_generation', time.time() - step_start)
            
            # Step 4: Update conversation session
            self._update_conversation_session(
                conversation_session, query, processed_query, response_data, retrieval_results
            )
            
            # Step 5: Calculate confidence and create response
            confidence = self._calculate_response_confidence(
                processed_query, retrieval_results, response_data
            )
            
            processing_time = time.time() - start_time
            
            # Create hybrid response
            hybrid_response = HybridRAGResponse(
                response=response_data['formatted_response'],
                confidence=confidence,
                processing_time=processing_time,
                query_analysis=self._format_query_analysis(processed_query),
                retrieval_explanation=retrieval_explanation,
                sources=self._format_sources(retrieval_results),
                conversation_context=conversation_session.get_current_context(),
                related_questions=response_data.get('related_questions', [])
            )
            
            # Update performance stats
            self._update_performance_stats(processing_time)
            
            logger.info(f"Query processed successfully in {processing_time:.2f}s")
            return hybrid_response
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            # Return error response
            return HybridRAGResponse(
                response=f"I apologize, but I encountered an error processing your query. Please try again.",
                confidence=0.0,
                processing_time=time.time() - start_time,
                query_analysis={},
                retrieval_explanation={'status': 'error'},
                sources=[],
                conversation_context={},
                related_questions=[]
            )
    
    def _get_or_create_session(self, session_id: str) -> ConversationSession:
        """Get or create a conversation session."""
        if session_id not in self.conversation_sessions:
            self.conversation_sessions[session_id] = ConversationSession()
        return self.conversation_sessions[session_id]

    def _create_out_of_scope_response(
        self,
        query: str,
        reason: str,
        response_text: str,
        processing_time: float
    ) -> HybridRAGResponse:
        """Create a graceful response for out-of-scope queries."""

        # Use the pre-generated response from scope_validator
        return HybridRAGResponse(
            response=response_text,
            confidence=100.0,  # Confident in scope detection
            processing_time=processing_time,
            query_analysis={
                'intent': 'out_of_scope',
                'reason': reason,
                'question_type': 'external_query'
            },
            retrieval_explanation={'status': 'out_of_scope', 'reason': reason},
            sources=[],
            conversation_context={},
            related_questions=[
                "What specializations are available in CSIT?",
                "Tell me about CSIT faculty members",
                "What events does CSIT organize?"
            ]
        )

    def _generate_response(self,
                          query: str,
                          processed_query,
                          retrieval_results: List[Tuple],
                          conversation_session: ConversationSession) -> Dict[str, Any]:
        """Generate response using new CSIT-focused prompts."""

        try:
            # Prepare context from retrieved documents
            context = self._prepare_context_string(retrieval_results)

            # Check if this is the first turn in the conversation
            is_first_turn = len(conversation_session.turns) == 0
            logger.info(f"Conversation turn count: {len(conversation_session.turns)}, is_first_turn: {is_first_turn}")

            # Build response prompt using new system
            response_prompt = build_response_prompt(
                query=query,
                context=context,
                intent=processed_query.detected_intent,
                departments=processed_query.detected_departments if processed_query.detected_departments else ['CSIT'],
                question_type=processed_query.question_type,
                is_first_turn=is_first_turn
            )

            # Generate response using Gemini
            query_analysis = QueryAnalysis(
                intent=processed_query.detected_intent,
                departments=processed_query.detected_departments if processed_query.detected_departments else ['CSIT'],
                keywords=processed_query.extracted_concepts if hasattr(processed_query, 'extracted_concepts') else [],
                question_type=processed_query.question_type,
                confidence=0.85
            )

            raw_response = self.gemini_client.generate_response(
                query=query,
                context_documents=[
                    {
                        'document': doc.page_content if hasattr(doc, 'page_content') else str(doc),
                        'metadata': doc.metadata if hasattr(doc, 'metadata') else {}
                    }
                    for doc, _, _ in retrieval_results
                ],
                query_analysis=query_analysis,
                system_prompt=get_system_prompt()
            )

            # Format response with source attribution
            formatted_response = raw_response.content

            # Add source attribution
            sources = [
                {
                    'title': doc.metadata.get('title', 'CSIT Document') if hasattr(doc, 'metadata') else 'CSIT Document',
                    'category': doc.metadata.get('category', '') if hasattr(doc, 'metadata') else '',
                    'url': doc.metadata.get('url', '') if hasattr(doc, 'metadata') else '',
                    'pdf_links': doc.metadata.get('pdf_links', []) if hasattr(doc, 'metadata') else []
                }
                for doc, _, _ in retrieval_results[:3]
            ]

            source_attribution = format_source_attribution(sources)
            formatted_response += source_attribution

            # Get related questions from query processor
            related_questions = self.query_processor.get_query_suggestions(query)[:3]

            return {
                'raw_response': raw_response.content,
                'formatted_response': formatted_response,
                'related_questions': related_questions,
                'template_used': processed_query.detected_intent
            }

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return {
                'raw_response': 'Error generating response',
                'formatted_response': 'I apologize, but I encountered an error generating a response. Please try again or contact the CSIT department office.',
                'related_questions': [],
                'template_used': 'error'
            }
    
    def _select_prompt_template(self, intent: str, processed_query) -> str:
        """Select appropriate prompt template based on intent."""
        
        if intent == 'comparison':
            return 'comparison_focused'
        elif intent == 'career_inquiry':
            return 'career_focused'
        elif intent == 'concern':
            return 'concern_addressing'
        else:
            return 'response_generation'
    
    def _prepare_context_string(self, retrieval_results: List[Tuple]) -> str:
        """Prepare context string from retrieved documents."""
        
        context_parts = []
        
        for i, (document, score, explanation) in enumerate(retrieval_results[:5], 1):
            title = document.metadata.get('title', f'Document {i}')
            category = document.metadata.get('category', 'general')
            
            context_part = f"**Source {i}: {title}** (Category: {category})\n"
            context_part += document.page_content[:800] + "...\n\n"
            
            context_parts.append(context_part)
        
        return '\n'.join(context_parts)
    
    def _format_response_master_style(self,
                                    raw_response: str,
                                    processed_query,
                                    retrieval_results: List[Tuple],
                                    conversation_session: ConversationSession) -> str:
        """Format response in master branch style."""
        
        # Extract query analysis for display
        intent = processed_query.detected_intent
        departments = processed_query.detected_departments
        emotions = processed_query.detected_emotions
        question_type = processed_query.question_type
        
        # Format sources
        sources = []
        for i, (document, score, explanation) in enumerate(retrieval_results[:3], 1):
            title = document.metadata.get('title', f'Document {i}')
            category = document.metadata.get('category', 'general')
            sources.append(f"   {i}. {title} ({category})")
        
        # Generate related questions
        related_questions = self._generate_related_questions_for_display(
            processed_query, conversation_session
        )
        
        # Build formatted response
        formatted = f"{raw_response}\n\n\n"
        
        # Add query analysis
        formatted += f"📊 Query Analysis:\n"
        formatted += f"   Intent: {intent}\n"
        if departments:
            formatted += f"   Departments: [{', '.join(departments)}]\n"
        if emotions and emotions != ['neutral']:
            formatted += f"   Emotional Tone: [{', '.join(emotions)}]\n"
        formatted += f"   Question Type: [{question_type}]\n\n"
        
        # Add sources
        if sources:
            formatted += f"📚 Sources:\n"
            formatted += '\n'.join(sources) + '\n\n'
        
        # Add related questions
        if related_questions:
            formatted += f"❓ Related questions you might ask:\n"
            for i, question in enumerate(related_questions, 1):
                formatted += f"   {i}. {question}\n"
            formatted += '\n'
        
        # Add confidence and metadata
        confidence = self._calculate_response_confidence(processed_query, retrieval_results, {'raw_response': raw_response})
        formatted += f"🎯 Confidence: {confidence:.1f}%\n"
        formatted += f"📄 Documents Retrieved: {len(retrieval_results)}\n"
        
        return formatted
    
    def _generate_related_questions(self, query: str, processed_query, response_summary: str) -> List[str]:
        """Generate related follow-up questions."""
        try:
            prompt_vars = {
                'query': query,
                'intent': processed_query.detected_intent,
                'departments': ', '.join(processed_query.detected_departments) or 'General',
                'response_summary': response_summary
            }
            
            system_prompt = self.prompt_manager.get_system_prompt('followup_generation')
            user_prompt = self.prompt_manager.format_prompt('followup_generation', **prompt_vars)
            
            # Use master branch's _make_request method
            full_followup_prompt = f"{system_prompt}\n\n{user_prompt}"
            followup_response = self.gemini_client._make_request(full_followup_prompt)
            
            # Parse questions from response
            questions = []
            for line in followup_response.split('\n'):
                if line.strip() and (line.strip().startswith('1.') or line.strip().startswith('2.') or line.strip().startswith('3.')):
                    question = line.strip()[2:].strip()
                    if question:
                        questions.append(question)
            
            return questions[:3]
            
        except Exception as e:
            logger.error(f"Error generating related questions: {e}")
            return []
    
    def _generate_related_questions_for_display(self, processed_query, conversation_session) -> List[str]:
        """Generate related questions for display based on context."""
        
        # Use query processor's built-in suggestion system
        suggestions = self.query_processor.get_query_suggestions(processed_query.original_query)
        
        # Enhance with conversation-aware suggestions
        conv_context = conversation_session.get_current_context()
        missing_info = conversation_session.get_missing_information(self.knowledge_graph)
        
        enhanced_suggestions = suggestions.copy()
        
        # Add suggestions for missing information
        for missing in missing_info[:2]:
            if missing == 'career_prospects':
                enhanced_suggestions.append("What are the job opportunities after graduation?")
            elif missing == 'theory_practice_balance':
                enhanced_suggestions.append("How much hands-on experience will I get in the program?")
            elif missing == 'reassurance':
                enhanced_suggestions.append("What support is available if I'm struggling with the program?")
        
        return enhanced_suggestions[:3]
    
    def _update_conversation_session(self,
                                   session: ConversationSession,
                                   query: str,
                                   processed_query,
                                   response_data: Dict[str, Any],
                                   retrieval_results: List[Tuple]):
        """Update conversation session with new turn."""
        
        # Extract response concepts (simple approach)
        response_concepts = self._extract_response_concepts(response_data['raw_response'])
        
        # Extract graph path from retrieval
        graph_path = []
        for document, _, explanation in retrieval_results[:3]:
            doc_concepts = explanation.get('contributing_concepts', [])
            graph_path.extend([concept for concept, _ in doc_concepts])
        
        session.add_turn(
            user_query=query,
            detected_concepts=processed_query.extracted_concepts,
            detected_departments=processed_query.detected_departments,
            emotional_state=processed_query.detected_emotions[0] if processed_query.detected_emotions else 'neutral',
            intent=processed_query.detected_intent,
            response_concepts=response_concepts,
            graph_path=list(set(graph_path))  # Remove duplicates
        )
    
    def _extract_response_concepts(self, response: str) -> List[str]:
        """Extract concepts from generated response."""
        
        concepts = []
        response_lower = response.lower()
        
        # Look for key concepts
        concept_keywords = [
            'bcit', 'se', 'cis', 'software engineering',
            'career', 'job', 'salary', 'company',
            'theory', 'practical', 'curriculum',
            'admission', 'merit'
        ]
        
        for keyword in concept_keywords:
            if keyword in response_lower:
                concepts.append(keyword)
        
        return concepts
    
    def _calculate_response_confidence(self,
                                     processed_query,
                                     retrieval_results: List[Tuple],
                                     response_data: Dict[str, Any]) -> float:
        """Calculate confidence score for the response."""
        
        confidence = 0.5  # Base confidence
        
        # Query processing confidence
        confidence += processed_query.confidence * 0.2
        
        # Retrieval quality
        if retrieval_results:
            avg_score = sum(score for _, score, _ in retrieval_results) / len(retrieval_results)
            # Convert to confidence boost (lower scores are better for FAISS distance)
            retrieval_confidence = 1.0 / (1.0 + avg_score)
            confidence += retrieval_confidence * 0.3
        
        # Response length and content quality (simple heuristic)
        if response_data.get('raw_response'):
            response_length = len(response_data['raw_response'])
            if 200 <= response_length <= 1000:  # Good response length
                confidence += 0.1
        
        # Source diversity
        if retrieval_results:
            categories = set()
            for document, _, _ in retrieval_results:
                categories.add(document.metadata.get('category', 'unknown'))
            if len(categories) > 1:
                confidence += 0.1
        
        return min(confidence * 100, 99.0)  # Convert to percentage, cap at 99%
    
    def _format_query_analysis(self, processed_query) -> Dict[str, Any]:
        """Format query analysis for response."""
        
        return {
            'intent': processed_query.detected_intent,
            'departments': processed_query.detected_departments,
            'emotions': processed_query.detected_emotions,
            'concepts': processed_query.extracted_concepts,
            'question_type': processed_query.question_type,
            'confidence': processed_query.confidence
        }
    
    def _format_sources(self, retrieval_results: List[Tuple]) -> List[Dict[str, Any]]:
        """Format sources for response."""
        
        sources = []
        for document, score, explanation in retrieval_results:
            sources.append({
                'title': document.metadata.get('title', 'Untitled'),
                'category': document.metadata.get('category', 'general'),
                'confidence': document.metadata.get('source_confidence', 'medium'),
                'score': float(score),
                'contributing_concepts': [concept for concept, _ in explanation.get('contributing_concepts', [])]
            })
        
        return sources
    
    def _extract_comparison_aspect(self, query: str) -> str:
        """Extract what aspect is being compared."""
        query_lower = query.lower()
        
        if 'curriculum' in query_lower or 'course' in query_lower:
            return 'curriculum'
        elif 'job' in query_lower or 'career' in query_lower:
            return 'career_prospects'
        elif 'salary' in query_lower or 'pay' in query_lower:
            return 'salary_prospects'
        elif 'difficult' in query_lower or 'hard' in query_lower:
            return 'difficulty_level'
        else:
            return 'general_comparison'
    
    def _extract_career_focus(self, query: str) -> str:
        """Extract career focus from query."""
        query_lower = query.lower()
        
        if 'startup' in query_lower:
            return 'startup_opportunities'
        elif 'multinational' in query_lower or 'big company' in query_lower:
            return 'corporate_opportunities'
        elif 'research' in query_lower:
            return 'research_opportunities'
        elif 'salary' in query_lower or 'pay' in query_lower:
            return 'compensation'
        else:
            return 'general_career_prospects'
    
    def _classify_concern_type(self, query: str, processed_query) -> str:
        """Classify the type of concern."""
        emotions = processed_query.detected_emotions
        
        if 'worried' in emotions or 'anxious' in emotions:
            return 'academic_anxiety'
        elif 'confused' in emotions:
            return 'confusion'
        elif 'career' in query.lower():
            return 'career_concern'
        else:
            return 'general_concern'
    
    def _get_student_context(self, conversation_session: ConversationSession) -> str:
        """Get student context from conversation."""
        context = conversation_session.get_current_context()
        
        interests = context.get('primary_interests', [])
        stage = context.get('decision_stage', 'exploration')
        
        return f"Decision stage: {stage}, Primary interests: {', '.join(interests[:3]) if interests else 'General exploration'}"
    
    def _update_performance_time(self, component: str, duration: float):
        """Update performance timing for a component."""
        if component not in self.performance_stats['component_times']:
            self.performance_stats['component_times'][component] = []
        
        self.performance_stats['component_times'][component].append(duration)
        
        # Keep only last 100 measurements
        if len(self.performance_stats['component_times'][component]) > 100:
            self.performance_stats['component_times'][component] = \
                self.performance_stats['component_times'][component][-100:]
    
    def _update_performance_stats(self, processing_time: float):
        """Update overall performance statistics."""
        self.performance_stats['total_queries'] += 1
        
        # Update rolling average
        current_avg = self.performance_stats['avg_response_time']
        total_queries = self.performance_stats['total_queries']
        
        new_avg = ((current_avg * (total_queries - 1)) + processing_time) / total_queries
        self.performance_stats['avg_response_time'] = new_avg
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get comprehensive system statistics."""
        
        stats = {
            'pipeline_stats': self.performance_stats.copy(),
            'faiss_stats': self.faiss_manager.get_index_stats(),
            'graph_stats': self.knowledge_graph.get_graph_statistics(),
            'session_stats': {
                'active_sessions': len(self.conversation_sessions),
                'total_turns': sum(len(session.turns) for session in self.conversation_sessions.values())
            }
        }
        
        # Calculate component averages
        for component, times in self.performance_stats['component_times'].items():
            if times:
                stats['pipeline_stats'][f'avg_{component}_time'] = sum(times) / len(times)
        
        return stats
    
    def clear_session(self, session_id: str):
        """Clear a conversation session."""
        if session_id in self.conversation_sessions:
            del self.conversation_sessions[session_id]
            logger.info(f"Cleared session {session_id}")
    
    def get_session_summary(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get summary of a conversation session."""
        if session_id in self.conversation_sessions:
            return self.conversation_sessions[session_id].get_conversation_summary()
        return None