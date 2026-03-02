"""
Upload CSIT Chatbot to Hugging Face Spaces using huggingface_hub
"""

from huggingface_hub import HfApi, create_repo, upload_folder
import os
from pathlib import Path

# Configuration
SPACE_NAME = "MMo4/csit-ned-chatbot"  # Your Space
HF_TOKEN = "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"  # Get from https://huggingface.co/settings/tokens

# Files/folders to upload
LOCAL_DIR = Path(__file__).parent  # Current directory (csit-ned-chatbot)

print("🚀 Starting upload to Hugging Face Spaces...")
print(f"📂 Local directory: {LOCAL_DIR}")
print(f"🎯 Target Space: {SPACE_NAME}")

# Initialize HF API with token
print("\n🔐 Authenticating...")
api = HfApi(token=HF_TOKEN)

# Make sure Space exists (it already does, so this is safe)
print(f"\n✅ Using existing Space: {SPACE_NAME}")

# Upload everything
print("\n📤 Uploading all files...")
print("This may take 5-10 minutes for all files...")

try:
    api.upload_folder(
        folder_path=LOCAL_DIR,
        repo_id=SPACE_NAME,
        repo_type="space",
        token=HF_TOKEN,
        ignore_patterns=[
            ".git/*",
            ".venv/*",
            "__pycache__/*",
            "*.pyc",
            ".env",
            "upload_to_hf.py",  # Don't upload this script itself
            ".gitignore_HF",
            "README_HF_DEPLOYMENT.md",
            "DEPLOYMENT_CHECKLIST.md",
        ],
        commit_message="Deploy CSIT chatbot via huggingface_hub",
    )

    print("\n✅ Upload complete!")
    print(f"\n🌐 View your Space: https://huggingface.co/spaces/{SPACE_NAME}")
    print("\n⏳ Wait 3-5 minutes for build to complete, then check Logs tab")

except Exception as e:
    print(f"\n❌ Error during upload: {e}")
    print("\nTroubleshooting:")
    print("1. Check your HF token is correct")
    print("2. Make sure token has WRITE permission")
    print("3. Verify Space exists: https://huggingface.co/spaces/MMo4/csit-ned-chatbot")
