from typing import List, Dict, Any, Optional, Tuple
import logging
from dataclasses import dataclass, asdict
from src.config import settings
from src.rag.gemini_client import get_gemini_client, QueryAnalysis, ResponseGeneration
from src.rag.vectorstore import get_vector_store
from src.rag.prompts import get_prompt_manager, ToneInstructions
from src.data.loader import get_knowledge_loader
from src.data.processor import get_text_processor, get_content_optimizer

logger = logging.getLogger(__name__)

@dataclass
class RAGResponse:
    """Complete response from the RAG pipeline"""
    query: str
    response_content: str
    query_analysis: QueryAnalysis
    retrieved_documents: List[Dict[str, Any]]
    confidence_score: float
    processing_time: float
    follow_up_questions: List[str]
    sources: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'query': self.query,
            'response_content': self.response_content,
            'query_analysis': asdict(self.query_analysis),
            'retrieved_documents': self.retrieved_documents,
            'confidence_score': self.confidence_score,
            'processing_time': self.processing_time,
            'follow_up_questions': self.follow_up_questions,
            'sources': self.sources
        }

class RAGPipeline:
    """Main RAG pipeline orchestrating all components"""
    
    def __init__(self):
        self.gemini_client = get_gemini_client()
        self.vector_store = get_vector_store()
        self.prompt_manager = get_prompt_manager()
        self.knowledge_loader = get_knowledge_loader()
        self.text_processor = get_text_processor()
        self.content_optimizer = get_content_optimizer()
        
        logger.info("RAG Pipeline initialized")
    
    def query(self, user_query: str, max_results: int = None) -> RAGResponse:
        """Process a user query through the complete RAG pipeline"""
        import time
        start_time = time.time()
        
        try:
            # Step 1: Analyze the user query
            logger.info(f"Processing query: {user_query[:100]}...")
            query_analysis = self.gemini_client.analyze_query(user_query)
            logger.debug(f"Query analysis: {asdict(query_analysis)}")
            
            # Step 2: Retrieve relevant documents
            max_results = max_results or settings.max_chunks_per_query
            retrieved_docs = self._retrieve_relevant_documents(
                user_query, query_analysis, max_results
            )
            
            # Step 3: Generate response using retrieved context
            response_generation = self._generate_contextual_response(
                user_query, retrieved_docs, query_analysis
            )
            
            # Step 4: Calculate processing metrics
            processing_time = time.time() - start_time
            confidence_score = self._calculate_confidence_score(
                query_analysis, retrieved_docs, response_generation
            )
            
            # Step 5: Extract sources
            sources = self._extract_source_references(retrieved_docs)
            
            # Create complete response
            rag_response = RAGResponse(
                query=user_query,
                response_content=response_generation.content,
                query_analysis=query_analysis,
                retrieved_documents=retrieved_docs,
                confidence_score=confidence_score,
                processing_time=processing_time,
                follow_up_questions=response_generation.follow_up_questions,
                sources=sources
            )
            
            logger.info(f"Query processed successfully in {processing_time:.2f}s")
            return rag_response
            
        except Exception as e:
            logger.error(f"RAG pipeline error: {e}")
            
            # Return error response
            return RAGResponse(
                query=user_query,
                response_content="I apologize, but I'm having trouble processing your question right now. Please try again.",
                query_analysis=QueryAnalysis(
                    intent="general", departments=[], emotional_tone="neutral",
                    keywords=[], question_type="factual", urgency="medium"
                ),
                retrieved_documents=[],
                confidence_score=0.0,
                processing_time=time.time() - start_time,
                follow_up_questions=[],
                sources=[]
            )
    
    def _retrieve_relevant_documents(self, query: str, analysis: QueryAnalysis, 
                                   max_results: int) -> List[Dict[str, Any]]:
        """Retrieve relevant documents based on query and analysis"""
        try:
            # Build search filters based on query analysis
            search_filters = self._build_search_filters(analysis)
            
            # Primary search - semantic similarity
            primary_results = self.vector_store.similarity_search(
                query, k=max_results, filter_dict=search_filters
            )
            
            # If we have specific departments, try department-specific search
            if analysis.departments and len(primary_results) < max_results:
                for dept in analysis.departments:
                    dept_results = self.vector_store.search_with_metadata_filter(
                        query, departments=[dept], k=2
                    )
                    primary_results.extend(dept_results)
            
            # Remove duplicates and limit results
            unique_results = self._deduplicate_results(primary_results)
            final_results = unique_results[:max_results]
            
            logger.info(f"Retrieved {len(final_results)} relevant documents")
            return final_results
            
        except Exception as e:
            logger.error(f"Document retrieval failed: {e}")
            return []
    
    def _build_search_filters(self, analysis: QueryAnalysis) -> Optional[Dict[str, Any]]:
        """Build search filters based on query analysis"""
        filters = {}
        
        # Filter by category if intent suggests specific category
        intent_to_category = {
            'comparison': 'comparisons',
            'career_inquiry': 'career_outcomes',
            'admission_question': 'admissions',
            'concern': 'student_concerns'
        }
        
        if analysis.intent in intent_to_category:
            filters['category'] = intent_to_category[analysis.intent]
        
        # Skip department filtering in ChromaDB for now due to operator limitations
        # We'll do post-filtering in Python if needed
        
        return filters if filters else None
    
    def _deduplicate_results(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate results based on document ID"""
        seen_ids = set()
        unique_results = []
        
        for result in results:
            doc_id = result.get('id', '')
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                unique_results.append(result)
        
        return unique_results
    
    def _generate_contextual_response(self, query: str, retrieved_docs: List[Dict[str, Any]], 
                                    analysis: QueryAnalysis) -> ResponseGeneration:
        """Generate response using retrieved context and query analysis"""
        try:
            # Select appropriate prompt template based on query intent
            template_name = self._select_prompt_template(analysis)
            
            # Format context from retrieved documents
            context_text = self._format_context_documents(retrieved_docs)
            
            # Get tone instructions
            tone_instructions = ToneInstructions.get_instructions(analysis.emotional_tone)
            
            # Build prompt variables
            prompt_vars = {
                'query': query,
                'intent': analysis.intent,
                'emotional_tone': analysis.emotional_tone,
                'departments': ', '.join(analysis.departments) if analysis.departments else 'All programs',
                'question_type': analysis.question_type,
                'urgency': analysis.urgency,
                'tone_instructions': tone_instructions,
                'context': context_text
            }
            
            # Generate response using Gemini
            response_generation = self.gemini_client.generate_response(
                query, retrieved_docs, analysis
            )
            
            return response_generation
            
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            return ResponseGeneration(
                content="I apologize, but I'm having trouble generating a response. Please try rephrasing your question.",
                tone=analysis.emotional_tone,
                confidence=0.0,
                sources_used=[],
                follow_up_questions=[]
            )
    
    def _select_prompt_template(self, analysis: QueryAnalysis) -> str:
        """Select appropriate prompt template based on query analysis"""
        if analysis.intent == 'comparison':
            return 'comparison_focused'
        elif analysis.intent == 'career_inquiry':
            return 'career_focused'
        elif analysis.intent == 'concern':
            return 'concern_addressing'
        else:
            return 'response_generation'
    
    def _format_context_documents(self, documents: List[Dict[str, Any]]) -> str:
        """Format retrieved documents into context text"""
        if not documents:
            return "No specific information found in the knowledge base."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            metadata = doc.get('metadata', {})
            content = doc.get('document', '')
            
            # Create context entry
            context_part = f"""
            Source {i} - {metadata.get('title', 'Unknown')}:
            Category: {metadata.get('category', 'N/A')}
            Programs: {', '.join(metadata.get('departments', []))}
            Content: {content[:600]}{'...' if len(content) > 600 else ''}
            """
            context_parts.append(context_part.strip())
        
        return '\n\n'.join(context_parts)
    
    def _calculate_confidence_score(self, analysis: QueryAnalysis, 
                                  retrieved_docs: List[Dict[str, Any]], 
                                  response: ResponseGeneration) -> float:
        """Calculate confidence score for the response"""
        confidence_factors = []
        
        # Factor 1: Number of relevant documents found
        doc_confidence = min(len(retrieved_docs) / settings.max_chunks_per_query, 1.0)
        confidence_factors.append(doc_confidence * 0.3)
        
        # Factor 2: Query specificity
        specificity_scores = {
            'specific': 0.9,
            'general': 0.7,
            'vague': 0.5
        }
        specificity_confidence = specificity_scores.get('general', 0.7)  # Default
        confidence_factors.append(specificity_confidence * 0.2)
        
        # Factor 3: Intent clarity
        intent_scores = {
            'comparison': 0.9,
            'career_inquiry': 0.8,
            'admission_question': 0.85,
            'general': 0.6,
            'concern': 0.7
        }
        intent_confidence = intent_scores.get(analysis.intent, 0.6)
        confidence_factors.append(intent_confidence * 0.3)
        
        # Factor 4: Response generation confidence
        confidence_factors.append(response.confidence * 0.2)
        
        final_confidence = sum(confidence_factors)
        return min(max(final_confidence, 0.0), 1.0)
    
    def _extract_source_references(self, documents: List[Dict[str, Any]]) -> List[str]:
        """Extract source references from retrieved documents"""
        sources = []
        
        for doc in documents:
            metadata = doc.get('metadata', {})
            chunk_id = metadata.get('chunk_id', 'Unknown')
            title = metadata.get('title', 'Untitled')
            category = metadata.get('category', '')
            
            source_ref = f"{title} ({category})"
            if source_ref not in sources:
                sources.append(source_ref)
        
        return sources
    
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get statistics about the RAG pipeline components"""
        try:
            vector_stats = self.vector_store.get_collection_stats()
            
            stats = {
                'vector_store': vector_stats,
                'embedding_model': settings.embedding_model,
                'max_chunks_per_query': settings.max_chunks_per_query,
                'similarity_threshold': settings.similarity_threshold,
                'available_gemini_keys': len(settings.get_active_gemini_keys())
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get pipeline stats: {e}")
            return {}

# Global instance
rag_pipeline = None

def get_rag_pipeline() -> RAGPipeline:
    """Get or create the global RAG pipeline instance"""
    global rag_pipeline
    if rag_pipeline is None:
        rag_pipeline = RAGPipeline()
    return rag_pipeline

def query_rag_system(user_query: str, max_results: int = None) -> RAGResponse:
    """Convenience function to query the RAG system"""
    pipeline = get_rag_pipeline()
    return pipeline.query(user_query, max_results)