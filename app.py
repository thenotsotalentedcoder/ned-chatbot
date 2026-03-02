"""
Hugging Face Spaces Deployment Wrapper
Imports and runs web_app_clean.py with HF-compatible configuration
"""

import os
import sys
from pathlib import Path

# Setup paths
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Override environment variables for Hugging Face Spaces
# HF Spaces provides secrets as environment variables
def setup_hf_environment():
    """Configure environment for Hugging Face Spaces"""

    # If running on HF Spaces, API keys will be in secrets
    # If running locally, will use .env file

    # Check if we're on Hugging Face (HF sets SPACE_ID)
    is_hf_space = os.getenv('SPACE_ID') is not None

    if is_hf_space:
        print("🤗 Running on Hugging Face Spaces")

        # HF Spaces: Read from HF secrets (set in Space settings)
        # Secrets are available as environment variables
        for i in range(1, 5):  # 4 Gemini keys
            hf_key = os.getenv(f'GEMINI_API_KEY_{i}')
            if hf_key:
                os.environ[f'GEMINI_API_KEY_{i}'] = hf_key
                print(f"✅ Loaded GEMINI_API_KEY_{i} from HF secrets")
    else:
        print("💻 Running locally - using .env file")
        from dotenv import load_dotenv
        load_dotenv()

# Setup environment before importing web_app_clean
setup_hf_environment()

# Import the actual application from web_app_clean.py
# This keeps all your UI and logic unchanged
from web_app_clean import app, get_html, rag_pipeline

# Export app for Hugging Face Spaces
# HF will automatically detect and run this
__all__ = ['app']

if __name__ == "__main__":
    import uvicorn

    # HF Spaces sets PORT environment variable
    port = int(os.getenv("PORT", 7860))  # 7860 is HF default

    print(f"🚀 Starting CSIT Chatbot on port {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
