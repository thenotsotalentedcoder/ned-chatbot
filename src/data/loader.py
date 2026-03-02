from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import logging
from dataclasses import dataclass
import yaml
from src.utils.helpers import extract_yaml_metadata, validate_metadata, get_file_paths

logger = logging.getLogger(__name__)

@dataclass
class DocumentChunk:
    """Represents a loaded document chunk with metadata"""
    chunk_id: str
    title: str
    content: str
    metadata: Dict[str, Any]
    file_path: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation"""
        return {
            'chunk_id': self.chunk_id,
            'title': self.title,
            'content': self.content,
            'metadata': self.metadata,
            'file_path': self.file_path
        }

class KnowledgeBaseLoader:
    """Loads and processes markdown documents from the knowledge base"""
    
    def __init__(self, knowledge_base_path: str):
        self.knowledge_base_path = Path(knowledge_base_path)
        self.chunks: List[DocumentChunk] = []
        
        if not self.knowledge_base_path.exists():
            logger.warning(f"Knowledge base path does not exist: {knowledge_base_path}")
    
    def load_all_documents(self) -> List[DocumentChunk]:
        """Load all markdown documents from the knowledge base"""
        logger.info(f"Loading documents from: {self.knowledge_base_path}")
        
        # Get all markdown files
        md_files = get_file_paths(self.knowledge_base_path, "*.md")
        
        if not md_files:
            logger.warning("No markdown files found in knowledge base")
            return []
        
        logger.info(f"Found {len(md_files)} markdown files")
        
        loaded_chunks = []
        for file_path in md_files:
            try:
                chunk = self._load_single_document(file_path)
                if chunk:
                    loaded_chunks.append(chunk)
                    logger.debug(f"Loaded: {chunk.chunk_id}")
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {e}")
                continue
        
        self.chunks = loaded_chunks
        logger.info(f"Successfully loaded {len(loaded_chunks)} document chunks")
        return loaded_chunks
    
    def _load_single_document(self, file_path: Path) -> Optional[DocumentChunk]:
        """Load a single markdown document"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Extract YAML metadata and content
            metadata, markdown_content = extract_yaml_metadata(content)
            
            if not metadata:
                logger.warning(f"No metadata found in {file_path}")
                return None
            
            # Validate metadata
            if not validate_metadata(metadata):
                logger.warning(f"Invalid metadata in {file_path}")
                return None
            
            # Create document chunk
            chunk = DocumentChunk(
                chunk_id=metadata['chunk_id'],
                title=metadata['title'],
                content=markdown_content,
                metadata=metadata,
                file_path=str(file_path)
            )
            
            return chunk
            
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            return None
    
    def load_by_category(self, category: str) -> List[DocumentChunk]:
        """Load documents from a specific category"""
        if not self.chunks:
            self.load_all_documents()
        
        category_chunks = [
            chunk for chunk in self.chunks 
            if chunk.metadata.get('category') == category
        ]
        
        logger.info(f"Found {len(category_chunks)} chunks in category: {category}")
        return category_chunks
    
    def load_by_department(self, department: str) -> List[DocumentChunk]:
        """Load documents related to a specific department"""
        if not self.chunks:
            self.load_all_documents()
        
        department_chunks = [
            chunk for chunk in self.chunks 
            if department in chunk.metadata.get('departments', [])
        ]
        
        logger.info(f"Found {len(department_chunks)} chunks for department: {department}")
        return department_chunks
    
    def search_by_keywords(self, keywords: List[str]) -> List[DocumentChunk]:
        """Search documents by keywords in metadata"""
        if not self.chunks:
            self.load_all_documents()
        
        keyword_set = set(word.lower() for word in keywords)
        matching_chunks = []
        
        for chunk in self.chunks:
            chunk_keywords = set(chunk.metadata.get('search_keywords', []))
            chunk_topics = set(chunk.metadata.get('topics', []))
            
            # Check if any keyword matches
            if keyword_set & (chunk_keywords | chunk_topics):
                matching_chunks.append(chunk)
        
        logger.info(f"Found {len(matching_chunks)} chunks matching keywords: {keywords}")
        return matching_chunks
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[DocumentChunk]:
        """Get a specific chunk by its ID"""
        if not self.chunks:
            self.load_all_documents()
        
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        
        return None
    
    def get_related_chunks(self, chunk_id: str) -> List[DocumentChunk]:
        """Get chunks related to a specific chunk"""
        chunk = self.get_chunk_by_id(chunk_id)
        if not chunk:
            return []
        
        related_ids = chunk.metadata.get('related_chunks', [])
        related_chunks = []
        
        for related_id in related_ids:
            related_chunk = self.get_chunk_by_id(related_id)
            if related_chunk:
                related_chunks.append(related_chunk)
        
        return related_chunks
    
    def validate_all_chunks(self) -> Dict[str, Any]:
        """Validate all loaded chunks and return statistics"""
        if not self.chunks:
            self.load_all_documents()
        
        validation_stats = {
            'total_chunks': len(self.chunks),
            'valid_chunks': 0,
            'invalid_chunks': 0,
            'missing_metadata': 0,
            'categories': {},
            'departments': {},
            'validation_errors': []
        }
        
        for chunk in self.chunks:
            try:
                if validate_metadata(chunk.metadata):
                    validation_stats['valid_chunks'] += 1
                    
                    # Count categories and departments
                    category = chunk.metadata.get('category')
                    if category:
                        validation_stats['categories'][category] = validation_stats['categories'].get(category, 0) + 1
                    
                    departments = chunk.metadata.get('departments', [])
                    for dept in departments:
                        validation_stats['departments'][dept] = validation_stats['departments'].get(dept, 0) + 1
                else:
                    validation_stats['invalid_chunks'] += 1
                    validation_stats['validation_errors'].append(f"Invalid metadata in {chunk.chunk_id}")
                    
            except Exception as e:
                validation_stats['invalid_chunks'] += 1
                validation_stats['validation_errors'].append(f"Error validating {chunk.chunk_id}: {e}")
        
        logger.info(f"Validation complete: {validation_stats['valid_chunks']} valid, {validation_stats['invalid_chunks']} invalid")
        return validation_stats
    
    def export_chunks_data(self) -> List[Dict[str, Any]]:
        """Export all chunks as list of dictionaries"""
        if not self.chunks:
            self.load_all_documents()
        
        return [chunk.to_dict() for chunk in self.chunks]

class MetadataManager:
    """Manager for knowledge base metadata files"""
    
    def __init__(self, metadata_path: str):
        self.metadata_path = Path(metadata_path)
        self.content_taxonomy = {}
        self.question_mapping = {}
    
    def load_content_taxonomy(self) -> Dict[str, Any]:
        """Load content taxonomy YAML file"""
        taxonomy_file = self.metadata_path / "content_taxonomy.yaml"
        
        if not taxonomy_file.exists():
            logger.warning(f"Content taxonomy file not found: {taxonomy_file}")
            return {}
        
        try:
            with open(taxonomy_file, 'r', encoding='utf-8') as f:
                self.content_taxonomy = yaml.safe_load(f) or {}
            logger.info("Content taxonomy loaded successfully")
            return self.content_taxonomy
        except Exception as e:
            logger.error(f"Failed to load content taxonomy: {e}")
            return {}
    
    def load_question_mapping(self) -> Dict[str, Any]:
        """Load question mapping YAML file"""
        mapping_file = self.metadata_path / "question_mapping.yaml"
        
        if not mapping_file.exists():
            logger.warning(f"Question mapping file not found: {mapping_file}")
            return {}
        
        try:
            with open(mapping_file, 'r', encoding='utf-8') as f:
                self.question_mapping = yaml.safe_load(f) or {}
            logger.info("Question mapping loaded successfully")
            return self.question_mapping
        except Exception as e:
            logger.error(f"Failed to load question mapping: {e}")
            return {}
    
    def get_category_info(self, category: str) -> Dict[str, Any]:
        """Get information about a specific category"""
        if not self.content_taxonomy:
            self.load_content_taxonomy()
        
        return self.content_taxonomy.get('categories', {}).get(category, {})
    
    def get_common_questions(self, category: str = None, department: str = None) -> List[str]:
        """Get common questions for category or department"""
        if not self.question_mapping:
            self.load_question_mapping()
        
        questions = []
        
        if category:
            questions.extend(self.question_mapping.get('by_category', {}).get(category, []))
        
        if department:
            questions.extend(self.question_mapping.get('by_department', {}).get(department, []))
        
        return questions

# Global instances
knowledge_loader = None
metadata_manager = None

def get_knowledge_loader(knowledge_base_path: str = None) -> KnowledgeBaseLoader:
    """Get or create the global knowledge base loader"""
    global knowledge_loader
    if knowledge_loader is None or knowledge_base_path:
        from src.config import settings
        path = knowledge_base_path or settings.knowledge_base_path
        knowledge_loader = KnowledgeBaseLoader(path)
    return knowledge_loader

def get_metadata_manager(metadata_path: str = None) -> MetadataManager:
    """Get or create the global metadata manager"""
    global metadata_manager
    if metadata_manager is None or metadata_path:
        from src.config import settings
        path = metadata_path or settings.metadata_path
        metadata_manager = MetadataManager(path)
    return metadata_manager