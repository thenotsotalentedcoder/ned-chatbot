import re
import yaml
import json
from typing import Dict, Any, List, Optional
from pathlib import Path
import logging

def setup_logging(level: str = "INFO"):
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger(__name__)

def extract_yaml_metadata(content: str) -> tuple[Dict[str, Any], str]:
    """Extract YAML frontmatter and content from markdown"""
    if content.startswith('---'):
        try:
            # Find the end of YAML frontmatter
            end_marker = content.find('\n---\n', 4)
            if end_marker == -1:
                end_marker = content.find('\n---', 4)
                if end_marker == -1:
                    return {}, content
            
            yaml_content = content[4:end_marker]
            markdown_content = content[end_marker + 4:].strip()
            
            metadata = yaml.safe_load(yaml_content)
            return metadata or {}, markdown_content
        except yaml.YAMLError as e:
            logging.warning(f"Failed to parse YAML metadata: {e}")
            return {}, content
    return {}, content

def clean_text(text: str) -> str:
    """Clean and normalize text content"""
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove markdown formatting for embedding
    text = re.sub(r'[#*`_\[\]()]', '', text)
    # Clean up multiple spaces
    text = ' '.join(text.split())
    return text.strip()

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks"""
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk = ' '.join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    
    return chunks

def validate_metadata(metadata: Dict[str, Any]) -> bool:
    """Validate metadata against required schema"""
    required_fields = [
        'chunk_id', 'title', 'category', 'subcategory', 
        'departments', 'topics', 'data_freshness'
    ]
    
    for field in required_fields:
        if field not in metadata:
            return False
    
    # Validate category values
    valid_categories = [
        'comparisons', 'departments', 'career_outcomes', 
        'admissions', 'misconceptions', 'student_concerns'
    ]
    
    if metadata.get('category') not in valid_categories:
        return False
    
    return True

def get_file_paths(directory: Path, pattern: str = "*.md") -> List[Path]:
    """Get all files matching pattern in directory recursively"""
    return list(directory.rglob(pattern))

def sanitize_filename(text: str) -> str:
    """Convert text to safe filename"""
    # Remove special characters and replace with underscores
    safe_text = re.sub(r'[^\w\s-]', '', text)
    # Replace spaces and multiple underscores with single underscore
    safe_text = re.sub(r'[-\s_]+', '_', safe_text)
    return safe_text.lower().strip('_')

def calculate_text_stats(text: str) -> Dict[str, int]:
    """Calculate basic text statistics"""
    words = text.split()
    return {
        'word_count': len(words),
        'character_count': len(text),
        'sentence_count': len(re.findall(r'[.!?]+', text)),
        'paragraph_count': len([p for p in text.split('\n\n') if p.strip()])
    }

def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from JSON or YAML file."""
    try:
        config_file = Path(config_path)
        
        if not config_file.exists():
            return {}
        
        with open(config_file, 'r', encoding='utf-8') as f:
            if config_path.endswith('.json'):
                return json.load(f)
            elif config_path.endswith('.yaml') or config_path.endswith('.yml'):
                return yaml.safe_load(f) or {}
            else:
                # Try JSON first, then YAML
                try:
                    f.seek(0)
                    return json.load(f)
                except json.JSONDecodeError:
                    f.seek(0)
                    return yaml.safe_load(f) or {}
                    
    except Exception as e:
        logging.warning(f"Error loading config from {config_path}: {e}")
        return {}