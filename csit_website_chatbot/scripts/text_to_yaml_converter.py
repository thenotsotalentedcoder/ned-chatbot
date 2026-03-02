import os
import random
from pathlib import Path
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
load_dotenv()

import google.generativeai as genai
import yaml
from datetime import date

# Adjust sys.path for local imports if running from a different directory
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.kb_writer_helpers import write_kb_file, sanitize_filename

# Global constants
MODEL_NAME = "gemini-2.0-flash-exp"
# The base folder for your website knowledge base, relative to the current script's parent (csit_website_chatbot)
BASE_KB_FOLDER = Path(__file__).resolve().parent.parent / "website_kb"

# YAML format reference for the LLM prompt (more comprehensive)
YAML_FORMAT_REFERENCE = """\
---\
chunk_id: "unique_identifier_lowercase_underscore"\
title: "Clear, Descriptive Title"\
category: "comparisons" | "career_outcomes" | "misconceptions" | "student_concerns" | "admissions" | "departments" | "research" | "events" | "faculty" | "projects" | "student_clubs" | "scholarships"\
subcategory: "curriculum" | "faculty" | "salary" | "job_roles" | "merit_data" | "myths" | "anxiety" | "overview" | "facilities" | "areas" | "members" | "committees" | "final_year_design_projects" | "collaborations" | "achievements" | "alumni" | "tech_fest" | "sports_fest" | "upcoming" | "undergraduate" | "postgraduate"\
departments: ["BCIT", "SE", "CIS"]  # Which programs this document covers (comma-separated if multiple)\
topics: ["programming", "theory", "jobs", "salary", "difficulty"]  # Key search terms (comma-separated)\
data_freshness: "2025-11-05"  # When this information was last verified\
source_confidence: "high" | "medium" | "low"\
data_type: "paragraph" | "table" | "image_ocr" | "mixed"\
common_questions: ["What's the difference between BCIT and SE?", "Which program has better job prospects?"] # Comma-separated list\
related_chunks: ["other_chunk_id_1", "other_chunk_id_2"]  # Links to related documents (comma-separated)\
validation_status: "verified" | "needs_review" | "draft"\
fact_checked: true | false\
fact_check_date: "2025-11-05"\
last_updated: "2025-11-05"\
update_frequency: "annual" | "semester" | "monthly" | "as_needed"\
emotional_context: "neutral" | "reassuring" | "informative" | "comparative"\
search_keywords: ["keyword1", "keyword2", "keyword3"] # Comma-separated list\
synonyms: ["alternative_terms", "common_variations"] # Comma-separated list\
content_length: 650  # Approximate word count\
readability_score: "easy" | "medium" | "complex"\
---\
# Your Content Title Here\
\
Write 500-700 words of comprehensive, accurate information.\
Include specific data, examples, and actionable advice.\
Use clear headings and bullet points for readability."""

def convert_text_to_yaml_markdown(model, raw_text: str, source_url: str) -> str:
    print("Converting text to YAML markdown using LLM...")
    
    today_date = date.today().isoformat()
    
    # Prepare prompt for Gemini to generate all metadata and content
    prompt = f'''
You are an expert in organizing and documenting educational content from university websites.
Your task is to take raw text content and its source URL, then generate a comprehensive Markdown document 
with a YAML frontmatter, adhering strictly to the provided format and dynamically populating the fields.

Raw Text Content:
{raw_text}

Source URL: {source_url}

Strict YAML Frontmatter and Markdown Content Format:
{YAML_FORMAT_REFERENCE}

Important Instructions for Generation:
-   **ALL METADATA FIELDS IN YAML MUST BE INCLUDED.** Do not omit any field from the `YAML_FORMAT_REFERENCE`.
-   Dynamically infer `chunk_id`, `title`, `category`, `subcategory`, `departments`, `topics`, `data_type`, `common_questions`, `related_chunks`, `search_keywords`, `synonyms`, `content_length`, `readability_score` from the `Raw Text Content`.
-   Set `data_freshness`, `fact_check_date`, `last_updated` to "{today_date}".
-   Set `source_url` to "{source_url}".
-   Set `source_confidence` to "medium" unless very high confidence is evident from text.
-   Set `validation_status` to "needs_review" for initial generation.
-   Set `fact_checked` to `false`.
-   Set `update_frequency` to "annual".
-   Set `emotional_context` to "informative" or as appropriate.
-   For fields that are lists (e.g., `departments`, `topics`, `common_questions`, `related_chunks`, `search_keywords`, `synonyms`):
    -   Generate these as **comma-separated strings within the YAML value**, e.g., `departments: "BCIT, SE, CIS"`.
    -   If a list field has no relevant items, leave its value empty (e.g., `related_chunks: ""`).
-   The `title` field in YAML should be the same as the `# Your Content Title Here` in the markdown body.
-   The markdown content should be a well-structured summary of the raw text, using headings, bullet points, etc.
-   Ensure the generated `content_length` accurately reflects the approximate word count of the generated markdown body.

Begin your response with the YAML frontmatter, followed by "---", then the markdown content. 
**DO NOT include any additional conversational text, explanations, or code blocks outside of the generated YAML and Markdown.**
'''

    # Generate content using Gemini
    response = model.generate_content(prompt)
    content = response.text
    
    print(f"Successfully generated YAML markdown for content from {source_url}")
    return content


if __name__ == "__main__":
    # Get Gemini API keys from environment variables
    api_keys = [os.getenv(f"GEMINI_API_KEY_{i}") for i in range(1, 8) if os.getenv(f"GEMINI_API_KEY_{i}")]
    if not api_keys:
        print("Error: No Gemini API keys found. Please set GEMINI_API_KEY_1 to GEMINI_API_KEY_7 in your .env file.")
        # sys.exit(1) # Consider exiting if keys are critical

    # Initialize Gemini model with a random API key
    genai.configure(api_key=random.choice(api_keys))
    model = genai.GenerativeModel(MODEL_NAME)
    
    print("\n--- Automated Text to Knowledge Base Converter (LLM-Driven) ---")
    
    # --- Hardcoded Input (Modify these values) ---
    raw_text = """
    The Department of Computer Science and Information Technology at NED University of Engineering & Technology is a hub of research and innovation in the field of computer science. The department's faculty and students are engaged in a wide range of research activities, exploring cutting-edge technologies and applications that have the potential to revolutionize the industry.

    The department's research initiatives span a wide range of topics, including artificial intelligence, machine learning, computer vision, natural language processing, data analytics, and software engineering. Faculty members are actively involved in research projects funded by national and international organizations, and students have the opportunity to participate in research activities as well, often as part of their coursework or through summer research programs.

    The department has state-of-the-art research facilities, including computer labs equipped with the latest hardware and software, as well as specialized labs for areas such as robotics, computer vision, and cybersecurity. The department also maintains collaborations with industry partners, allowing students and faculty to work on real-world problems and gain valuable industry experience.

    The department's research contributions are well recognized in the academic community, with publications in top-tier conferences and journals. The research findings of the department's faculty and students have the potential to impact various sectors, including healthcare, finance, transportation, and education, among others.
    """
    source_url = "https://cct.neduet.edu.pk/research"
    # --- End Hardcoded Input ---

    if not raw_text:
        print("No text provided. Exiting.")
        sys.exit(1)

    if not source_url:
        print("Source URL is required. Exiting.")
        sys.exit(1)

    # Generate the full content with YAML frontmatter from LLM
    llm_generated_full_content = convert_text_to_yaml_markdown(
        model=model, 
        raw_text=raw_text, 
        source_url=source_url
    )

    # Extract content_title, category, subcategory from the LLM-generated YAML
    try:
        # Find the YAML frontmatter section
        yaml_start = llm_generated_full_content.find("---")
        # Ensure we find the *second* --- to delimit the YAML block
        yaml_end = llm_generated_full_content.find("---", yaml_start + 3)
        
        if yaml_start != -1 and yaml_end != -1:
            yaml_str = llm_generated_full_content[yaml_start + 3:yaml_end].strip()
            metadata = yaml.safe_load(yaml_str)
            
            content_title = metadata.get('title', 'Untitled Content')
            category = metadata.get('category', 'Misc')
            subcategory = metadata.get('subcategory', 'General')
        else:
            raise ValueError("Could not extract YAML frontmatter. Check LLM output format.")
            
    except Exception as e:
        print(f"Error parsing LLM-generated YAML: {e}. Falling back to default values.")
        content_title = "Untitled Content"
        category = "Misc"
        subcategory = "General"
    
    # Derive the relative path for saving the file
    sanitized_title_for_filename = sanitize_filename(content_title)
    
    # Construct the full relative path parts for the folder structure and filename
    rel_path_parts = [category, subcategory, sanitized_title_for_filename]

    # Save the markdown file
    write_kb_file(BASE_KB_FOLDER, rel_path_parts, llm_generated_full_content)

    print(f"\n✅ Successfully created: {BASE_KB_FOLDER}/{'/'.join(rel_path_parts)}.md")
    print("Extraction and conversion complete.")
