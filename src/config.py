import os
from typing import List
try:
    from pydantic_settings import BaseSettings
except ImportError:
    from pydantic import BaseSettings
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    # Gemini API Keys (8 keys for rotation)
    gemini_api_keys: List[str] = [
        os.getenv(f"GEMINI_API_KEY_{i}", "") for i in range(1, 9)
    ]
    
    # Vector Database Settings
    chroma_persist_directory: str = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
    collection_name: str = os.getenv("COLLECTION_NAME", "csit_knowledge_base")
    
    # Embedding Model
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    
    # Development Settings
    debug: bool = os.getenv("DEBUG", "True").lower() == "true"
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    
    # Knowledge Base Settings (Updated for CSIT + SE/CIS)
    knowledge_base_paths: dict = {
        'csit_website': 'csit_website_chatbot/website_kb/cct.neduet.edu.pk',
        'csit_academics': 'knowledge_base/processed_chunks/academics',
        'se_academics': 'knowledge_base/processed_chunks/SE_academics',
        'cis_academics': 'knowledge_base/processed_chunks/CIS_academics'
    }
    # Legacy path for backward compatibility
    knowledge_base_path: str = "knowledge_base/processed_chunks"
    metadata_path: str = "knowledge_base/metadata"
    
    # RAG Pipeline Settings
    max_chunks_per_query: int = 5
    similarity_threshold: float = 0.7
    context_window_size: int = 4000
    
    def get_active_gemini_keys(self) -> List[str]:
        """Return only non-empty Gemini API keys"""
        return [key for key in self.gemini_api_keys if key.strip()]
    
    class Config:
        env_file = ".env"
        case_sensitive = False
        extra = "allow"

settings = Settings()