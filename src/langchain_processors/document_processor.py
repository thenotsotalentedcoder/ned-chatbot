"""
LangChain document processor for CSIT RAG system.
Handles loading and processing of YAML+Markdown documents.
"""

import os
import yaml
from typing import List, Dict, Any, Optional
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import logging

logger = logging.getLogger(__name__)

class LangChainDocumentProcessor:
    """Processes YAML+Markdown documents using LangChain pipeline."""
    
    def __init__(self, knowledge_base_path: str):
        self.knowledge_base_path = Path(knowledge_base_path)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_documents(self) -> List[Document]:
        """Load all YAML+Markdown documents from knowledge base."""
        documents = []

        try:
            # Handle two patterns:
            # Pattern 1: Files directly in KB path (academics, website KB)
            # Pattern 2: Files in subdirectories (old structure support)

            # Get the base category from the path (e.g., 'academics', 'cct.neduet.edu.pk')
            base_category = self.knowledge_base_path.name

            # First, check for files directly in the KB path
            direct_files = list(self.knowledge_base_path.glob("*.md"))
            if direct_files:
                logger.info(f"Found {len(direct_files)} files directly in {base_category}")
                for md_file in direct_files:
                    doc = self._process_single_document(md_file, base_category)
                    if doc:
                        documents.append(doc)

            # Then, check for files in subdirectories
            for item in self.knowledge_base_path.iterdir():
                if item.is_dir():
                    category = item.name
                    subdir_files = list(item.glob("*.md"))
                    if subdir_files:
                        logger.info(f"Found {len(subdir_files)} files in subdirectory {category}")
                        for md_file in subdir_files:
                            doc = self._process_single_document(md_file, category)
                            if doc:
                                documents.append(doc)

            logger.info(f"Loaded {len(documents)} documents from knowledge base")
            return documents

        except Exception as e:
            logger.error(f"Error loading documents: {e}")
            return []
    
    def _process_single_document(self, file_path: Path, category: str) -> Optional[Document]:
        """Process a single YAML+Markdown document."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split YAML frontmatter and markdown content
            if content.startswith('---'):
                parts = content.split('---', 2)
                if len(parts) >= 3:
                    yaml_content = parts[1].strip()
                    markdown_content = parts[2].strip()
                else:
                    logger.warning(f"Invalid YAML frontmatter in {file_path}")
                    return None
            else:
                logger.warning(f"No YAML frontmatter found in {file_path}")
                return None
            
            # Parse YAML metadata
            try:
                metadata = yaml.safe_load(yaml_content)
            except yaml.YAMLError as e:
                logger.error(f"Error parsing YAML in {file_path}: {e}")
                return None
            
            # Add file-level metadata (don't overwrite YAML category if present)
            metadata.update({
                'source_file': str(file_path),
                'file_name': file_path.stem
            })

            # Only set category from folder name if not in YAML
            if 'category' not in metadata:
                metadata['category'] = category
            
            # Create LangChain document
            document = Document(
                page_content=markdown_content,
                metadata=metadata
            )
            
            return document
            
        except Exception as e:
            logger.error(f"Error processing {file_path}: {e}")
            return None
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks using advanced text splitter."""
        try:
            # Use LangChain's text splitter
            split_docs = self.text_splitter.split_documents(documents)
            
            # Enhance metadata for each chunk
            for i, doc in enumerate(split_docs):
                doc.metadata['chunk_index'] = i
                doc.metadata['chunk_size'] = len(doc.page_content)
                
                # Extract key concepts for graph building
                doc.metadata['extracted_concepts'] = self._extract_concepts(doc.page_content)
            
            logger.info(f"Split {len(documents)} documents into {len(split_docs)} chunks")
            return split_docs
            
        except Exception as e:
            logger.error(f"Error splitting documents: {e}")
            return documents
    
    def _extract_concepts(self, content: str) -> List[str]:
        """Extract key concepts from document content for graph building."""
        # Simple concept extraction - can be enhanced later
        concepts = []
        
        # Look for program names
        programs = ['BCIT', 'SE', 'CIS', 'Software Engineering', 'Computer Engineering']
        for program in programs:
            if program.lower() in content.lower():
                concepts.append(program)
        
        # Look for key topics
        topics = ['career', 'job', 'salary', 'theory', 'practical', 'curriculum', 'admission']
        for topic in topics:
            if topic.lower() in content.lower():
                concepts.append(topic)
        
        # Look for emotions
        emotions = ['anxiety', 'worry', 'concern', 'confident', 'confused']
        for emotion in emotions:
            if emotion.lower() in content.lower():
                concepts.append(emotion)
        
        return list(set(concepts))  # Remove duplicates
    
    def process_documents(self) -> List[Document]:
        """Full document processing pipeline."""
        logger.info("Starting document processing pipeline")
        
        # Load documents
        documents = self.load_documents()
        if not documents:
            return []
        
        # Split into chunks
        chunks = self.split_documents(documents)
        
        logger.info(f"Document processing complete: {len(chunks)} chunks ready")
        return chunks
    
    def get_document_statistics(self, documents: List[Document]) -> Dict[str, Any]:
        """Get statistics about processed documents."""
        stats = {
            'total_documents': len(documents),
            'categories': {},
            'departments': {},
            'total_content_length': 0,
            'average_chunk_size': 0
        }
        
        for doc in documents:
            metadata = doc.metadata
            
            # Count by category
            category = metadata.get('category', 'unknown')
            stats['categories'][category] = stats['categories'].get(category, 0) + 1
            
            # Count by departments
            departments = metadata.get('departments', [])
            if isinstance(departments, list):
                for dept in departments:
                    stats['departments'][dept] = stats['departments'].get(dept, 0) + 1
            
            # Content length
            stats['total_content_length'] += len(doc.page_content)
        
        # Calculate average
        if len(documents) > 0:
            stats['average_chunk_size'] = stats['total_content_length'] // len(documents)
        
        return stats