from typing import List, Dict, Any, Optional, Tuple
import re
import logging
from dataclasses import dataclass
from src.utils.helpers import clean_text, chunk_text, calculate_text_stats
from src.data.loader import DocumentChunk

logger = logging.getLogger(__name__)

@dataclass
class ProcessedChunk:
    """Represents a processed text chunk ready for embedding"""
    original_chunk_id: str
    chunk_index: int
    content: str
    metadata: Dict[str, Any]
    embedding_text: str
    word_count: int
    
    def to_vector_store_format(self) -> Tuple[str, Dict[str, Any]]:
        """Convert to format suitable for vector store"""
        doc_id = f"{self.original_chunk_id}_chunk_{self.chunk_index}"
        
        # Combine metadata with chunk-specific info
        vector_metadata = self.metadata.copy()
        
        # Convert lists to strings for ChromaDB compatibility
        for key, value in vector_metadata.items():
            if isinstance(value, list):
                vector_metadata[key] = ', '.join(str(item) for item in value)
        
        vector_metadata.update({
            'original_chunk_id': self.original_chunk_id,
            'chunk_index': self.chunk_index,
            'word_count': self.word_count,
            'doc_id': doc_id
        })
        
        return doc_id, vector_metadata

class TextProcessor:
    """Processes text content for optimal embedding and retrieval"""
    
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def process_document_chunk(self, doc_chunk: DocumentChunk) -> List[ProcessedChunk]:
        """Process a document chunk into smaller embedding-ready chunks"""
        try:
            # Clean the content for processing
            cleaned_content = self._clean_markdown_content(doc_chunk.content)
            
            # Create embedding text (includes title and key metadata)
            embedding_text = self._create_embedding_text(doc_chunk, cleaned_content)
            
            # Check if content is small enough to be a single chunk
            if len(cleaned_content.split()) <= self.chunk_size:
                return [self._create_single_processed_chunk(doc_chunk, cleaned_content, embedding_text)]
            
            # Split into multiple chunks
            text_chunks = chunk_text(cleaned_content, self.chunk_size, self.overlap)
            
            processed_chunks = []
            for i, chunk_content in enumerate(text_chunks):
                # Create embedding text for each chunk
                chunk_embedding_text = self._create_chunk_embedding_text(
                    doc_chunk, chunk_content, i
                )
                
                processed_chunk = ProcessedChunk(
                    original_chunk_id=doc_chunk.chunk_id,
                    chunk_index=i,
                    content=chunk_content,
                    metadata=doc_chunk.metadata,
                    embedding_text=chunk_embedding_text,
                    word_count=len(chunk_content.split())
                )
                
                processed_chunks.append(processed_chunk)
            
            logger.debug(f"Split {doc_chunk.chunk_id} into {len(processed_chunks)} chunks")
            return processed_chunks
            
        except Exception as e:
            logger.error(f"Error processing document chunk {doc_chunk.chunk_id}: {e}")
            return []
    
    def _create_single_processed_chunk(self, doc_chunk: DocumentChunk, 
                                     cleaned_content: str, embedding_text: str) -> ProcessedChunk:
        """Create a single processed chunk for small documents"""
        return ProcessedChunk(
            original_chunk_id=doc_chunk.chunk_id,
            chunk_index=0,
            content=cleaned_content,
            metadata=doc_chunk.metadata,
            embedding_text=embedding_text,
            word_count=len(cleaned_content.split())
        )
    
    def _clean_markdown_content(self, content: str) -> str:
        """Clean markdown content while preserving structure"""
        # Remove excessive whitespace but preserve paragraph breaks
        content = re.sub(r'\n{3,}', '\n\n', content)
        
        # Clean markdown syntax for better readability
        content = re.sub(r'^#{1,6}\s+', '', content, flags=re.MULTILINE)  # Remove headers
        content = re.sub(r'\*\*(.*?)\*\*', r'\1', content)  # Remove bold
        content = re.sub(r'\*(.*?)\*', r'\1', content)  # Remove italic
        content = re.sub(r'`(.*?)`', r'\1', content)  # Remove code ticks
        content = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', content)  # Remove links, keep text
        
        # Clean up bullet points
        content = re.sub(r'^[-*+]\s+', '• ', content, flags=re.MULTILINE)
        
        # Remove table formatting
        content = re.sub(r'\|.*?\|', '', content)
        content = re.sub(r'^[-+|:\s]+$', '', content, flags=re.MULTILINE)
        
        # Clean excessive whitespace
        content = re.sub(r'\s+', ' ', content)
        content = re.sub(r'\n\s*\n', '\n\n', content)
        
        return content.strip()
    
    def _create_embedding_text(self, doc_chunk: DocumentChunk, content: str) -> str:
        """Create optimized text for embedding generation"""
        parts = []
        
        # Add title and category info
        parts.append(f"Title: {doc_chunk.title}")
        
        category = doc_chunk.metadata.get('category', '')
        if category:
            parts.append(f"Category: {category}")
        
        # Add department information
        departments = doc_chunk.metadata.get('departments', [])
        if departments:
            parts.append(f"Programs: {', '.join(departments)}")
        
        # Add key topics
        topics = doc_chunk.metadata.get('topics', [])
        if topics:
            parts.append(f"Topics: {', '.join(topics)}")
        
        # Add main content
        parts.append(f"Content: {content}")
        
        return '\n'.join(parts)
    
    def _create_chunk_embedding_text(self, doc_chunk: DocumentChunk, 
                                   chunk_content: str, chunk_index: int) -> str:
        """Create embedding text for a specific chunk"""
        parts = []
        
        # Add document context
        parts.append(f"Document: {doc_chunk.title}")
        parts.append(f"Part {chunk_index + 1}")
        
        category = doc_chunk.metadata.get('category', '')
        if category:
            parts.append(f"Category: {category}")
        
        departments = doc_chunk.metadata.get('departments', [])
        if departments:
            parts.append(f"Programs: {', '.join(departments)}")
        
        # Add chunk content
        parts.append(f"Content: {chunk_content}")
        
        return '\n'.join(parts)
    
    def extract_key_phrases(self, text: str, max_phrases: int = 10) -> List[str]:
        """Extract key phrases from text for better searchability"""
        # Simple key phrase extraction (can be enhanced with NLP libraries)
        
        # Find noun phrases (simple pattern)
        noun_phrases = re.findall(r'\b[A-Z][a-z]+(?:\s+[a-z]+)*\b', text)
        
        # Find technical terms (capitalized words or abbreviations)
        technical_terms = re.findall(r'\b[A-Z]{2,}\b|\b[A-Z][a-z]*[A-Z][a-z]*\b', text)
        
        # Find important phrases (words near "important", "key", "main", etc.)
        importance_pattern = r'(?:important|key|main|primary|essential|critical|significant)\s+(\w+(?:\s+\w+){0,2})'
        important_phrases = re.findall(importance_pattern, text, re.IGNORECASE)
        
        # Combine and deduplicate
        all_phrases = noun_phrases + technical_terms + important_phrases
        unique_phrases = list(set(phrase.strip() for phrase in all_phrases if len(phrase.strip()) > 3))
        
        # Sort by length and return top phrases
        unique_phrases.sort(key=len, reverse=True)
        return unique_phrases[:max_phrases]
    
    def enhance_metadata(self, doc_chunk: DocumentChunk) -> Dict[str, Any]:
        """Enhance metadata with processed text statistics and extracted features"""
        enhanced_metadata = doc_chunk.metadata.copy()
        
        # Calculate text statistics
        text_stats = calculate_text_stats(doc_chunk.content)
        enhanced_metadata['text_stats'] = text_stats
        
        # Extract key phrases
        key_phrases = self.extract_key_phrases(doc_chunk.content)
        enhanced_metadata['extracted_phrases'] = key_phrases
        
        # Add processing metadata
        enhanced_metadata['processed_at'] = '2024-08-27'  # Would use current timestamp
        enhanced_metadata['processor_version'] = '1.0'
        
        return enhanced_metadata

class ContentOptimizer:
    """Optimizes content for better retrieval and relevance"""
    
    def __init__(self):
        self.department_synonyms = {
            'BCIT': ['Computer Science', 'CS', 'BCIT'],
            'SE': ['Software Engineering', 'Software Engineering', 'SE'],
            'CIS': ['Computer Engineering', 'Computer Information Systems', 'CIS']
        }
        
        self.topic_synonyms = {
            'programming': ['coding', 'development', 'software development'],
            'theory': ['theoretical', 'academic', 'mathematical'],
            'practical': ['hands-on', 'applied', 'industry-focused'],
            'career': ['job', 'employment', 'profession', 'work'],
            'salary': ['pay', 'income', 'compensation', 'earnings']
        }
    
    def optimize_for_search(self, processed_chunk: ProcessedChunk) -> ProcessedChunk:
        """Optimize processed chunk for better search performance"""
        # Add synonym expansion to embedding text
        optimized_text = self._expand_synonyms(processed_chunk.embedding_text)
        
        # Add common questions context if available
        common_questions = processed_chunk.metadata.get('common_questions', [])
        if common_questions:
            questions_text = ' '.join(common_questions)
            optimized_text += f"\nRelated questions: {questions_text}"
        
        # Create optimized chunk
        optimized_chunk = ProcessedChunk(
            original_chunk_id=processed_chunk.original_chunk_id,
            chunk_index=processed_chunk.chunk_index,
            content=processed_chunk.content,
            metadata=processed_chunk.metadata,
            embedding_text=optimized_text,
            word_count=processed_chunk.word_count
        )
        
        return optimized_chunk
    
    def _expand_synonyms(self, text: str) -> str:
        """Expand text with relevant synonyms for better matching"""
        expanded_text = text
        
        # Add department synonyms
        for dept, synonyms in self.department_synonyms.items():
            if dept in text:
                expanded_text += f" {' '.join(synonyms)}"
        
        # Add topic synonyms
        for topic, synonyms in self.topic_synonyms.items():
            if topic in text.lower():
                expanded_text += f" {' '.join(synonyms)}"
        
        return expanded_text

# Global instances
text_processor = None
content_optimizer = None

def get_text_processor(chunk_size: int = 500, overlap: int = 50) -> TextProcessor:
    """Get or create the global text processor"""
    global text_processor
    if text_processor is None:
        text_processor = TextProcessor(chunk_size, overlap)
    return text_processor

def get_content_optimizer() -> ContentOptimizer:
    """Get or create the global content optimizer"""
    global content_optimizer
    if content_optimizer is None:
        content_optimizer = ContentOptimizer()
    return content_optimizer