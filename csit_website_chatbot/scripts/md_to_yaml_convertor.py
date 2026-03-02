import os
import random
from pathlib import Path
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
load_dotenv()

import google.generativeai as genai
import yaml # Added import for PyYAML
import json # Added import for json

# Global constants
MODEL_NAME = "gemini-2.0-flash-exp"
BASE_PATH = Path("../website_kb")

YAML_FORMAT = """
---
chunk_id: "unique_identifier_lowercase_underscore"
title: "Clear, Descriptive Title"
category: "about" | "research" | "programmes" | "faculty" | "projects" | "acheivements" | "events" | "student_clubs" | "nf_scholarship"
subcategory: "contact_us" | "undergraduate" | "masters" | "phd" | "obe" | "faculty_members" | "departmental_committees" | "final_year_design_projects" | "collaborations" | "faculty_achievement" | "student_achievement" | "shining_stars_csit_alumni" | "leetcode_ranking" | "tech_fest" | "sports_fest" | "departmental_activities" | "upcoming_external_events" | "report_an_event" | "undergraduate_scholarship" | "postgraduate_scholarship"
topics: ["programming", "theory", "jobs", "salary", "difficulty"]  # Key search terms
data_freshness: "2024-08-27"  # When this information was last verified
source_confidence: "high" | "medium" | "low"
data_type: "factual" | "subjective" | "mixed"
common_questions:
  - "What's the difference between BCIT and SE?"
  - "Which program has better job prospects?"
related_chunks: ["other_chunk_id_1", "other_chunk_id_2"]  # Links to related documents
validation_status: "verified" | "needs_review" | "draft"
fact_checked: true | false
fact_check_date: "2024-08-27"
last_updated: "2024-08-27"
update_frequency: "annual" | "semester" | "monthly" | "as_needed"
emotional_context: "neutral" | "reassuring" | "informative" | "comparative"
search_keywords: ["keyword1", "keyword2", "keyword3"]
synonyms: ["alternative_terms", "common_variations"]
content_length: 650  # Approximate word count
readability_score: "easy" | "medium" | "complex"
---
"""

def generate_metadata_with_llm(markdown_content: str, api_keys: List[str], existing_metadata: Dict[str, Any]) -> str:
    existing_metadata_str = json.dumps(existing_metadata, indent=4) if existing_metadata else "{}"
    prompt = f"""
        Given the following markdown content, and existing metadata (if any), generate NEW metadata in the YAML format provided. 
        
        When generating the new metadata, ALWAYS prioritize and merge the information from the "Existing Metadata" section into the new YAML output. For example, retain the 'url', 'depth', and 'type' from existing metadata.
        Fill in other fields (like 'title', 'category', 'topics', 'data_freshness', etc.) based on the Markdown Content.
        If a field is not applicable or information is not present, use appropriate defaults or leave it empty if the format allows.

        YAML Format:
        {YAML_FORMAT}

        Existing Metadata:
        {existing_metadata_str}

        Markdown Content:
        {markdown_content}
        Critically, your output MUST be ONLY the YAML metadata, enclosed within the '---' delimiters, and nothing else. Do NOT include any additional text, explanations, or code block wrappers (like ```yaml).
        """
    
    random.shuffle(api_keys) # Shuffle to distribute load
    for api_key in api_keys:
        try:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel(MODEL_NAME)
            response = model.generate_content(prompt)
            yaml_string = response.text.strip()
            
            # Aggressively strip code block wrappers
            if yaml_string.startswith("```yaml"):
                yaml_string = yaml_string[7:].strip()
            if yaml_string.endswith("```"):
                yaml_string = yaml_string[:-3].strip()
            
            if yaml_string.startswith("```"):
                yaml_string = yaml_string[3:].strip()
            if yaml_string.endswith("```"):
                yaml_string = yaml_string[:-3].strip()

            return yaml_string
        except Exception as e:
            print(f"API Key {api_key[:5]}... failed: {e}. Trying next key.")

    raise Exception("All API keys failed to generate metadata.")

def prepend_metadata_to_markdown(filepath: Path, metadata: str, original_content: str):
    # The metadata string should already include the --- delimiters
    updated_content = f"{metadata.strip()}\n{original_content.strip()}"
    filepath.write_text(updated_content, encoding="utf-8")
    print(f"Updated: {filepath} with new metadata.")

def main():
    target_dir = BASE_PATH / "cct.neduet.edu.pk"
    print(f"Target directory: {target_dir.resolve()}")
    
    if not target_dir.exists():
        print(f"Error: Directory {target_dir.resolve()} does not exist.")
        return
    
    # Collect all available GEMINI_API_KEYs
    api_keys = [os.getenv(f"GEMINI_API_KEY_{i}") for i in range(1, 8) if os.getenv(f"GEMINI_API_KEY_{i}")]
    if not api_keys:
        print("Error: No GEMINI_API_KEY found in environment variables. Please set at least one GEMINI_API_KEY_1 to GEMINI_API_KEY_7.")
        return
    
    markdown_files = list(target_dir.glob("**/*.md"))
    if not markdown_files:
        print(f"No markdown files found in {target_dir.resolve()} or its subdirectories.")
        return

    print(f"Found {len(markdown_files)} markdown files. Starting processing...")

    for md_file in markdown_files:
        print(f"Processing {md_file}...")
        full_content = md_file.read_text(encoding="utf-8")
        
        # Separate existing front matter from the actual markdown content
        clean_markdown_content = full_content
        existing_metadata = {}
        front_matter_delimiter_count = 0
        front_matter_start_index = -1
        front_matter_end_index = -1

        lines = full_content.splitlines()
        for i, line in enumerate(lines):
            if line.strip() == "---":
                front_matter_delimiter_count += 1
                if front_matter_delimiter_count == 1:
                    front_matter_start_index = i
                elif front_matter_delimiter_count == 2:
                    front_matter_end_index = i
                    break
        
        if front_matter_delimiter_count >= 2 and front_matter_start_index != -1 and front_matter_end_index != -1:
            # Existing front matter found, extract it
            metadata_str = "\n".join(lines[front_matter_start_index + 1:front_matter_end_index])
            try:
                existing_metadata = yaml.safe_load(metadata_str)
                print(f"Extracted existing metadata: {existing_metadata}")
            except yaml.YAMLError as e:
                print(f"Error parsing existing YAML in {md_file}: {e}. Treating as no existing metadata.")
                existing_metadata = {}
            
            clean_markdown_content = "\n".join(lines[front_matter_end_index + 1:])

        try:
            generated_metadata = generate_metadata_with_llm(clean_markdown_content, api_keys, existing_metadata)
            # Ensure generated_metadata includes the triple dashes
            if not generated_metadata.startswith("---\n"):
                generated_metadata = "---\n" + generated_metadata
            if not generated_metadata.endswith("\n---"):
                generated_metadata = generated_metadata + "\n---"

            prepend_metadata_to_markdown(md_file, generated_metadata, clean_markdown_content)
        except Exception as e:
            print(f"Error processing {md_file}: {e}")

if __name__ == "__main__":
    main()

