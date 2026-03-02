import os
from pathlib import Path
from typing import List

def write_kb_file(base_folder: Path, rel_path_parts: List[str], content: str):
    """
    Writes a markdown file. Assumes 'content' already contains YAML frontmatter.
    base_folder / rel_path_parts[:-1] => creates subfolders
    base_folder / rel_path_parts[-1] => filename.md
    """
    output_dir = base_folder.joinpath(*rel_path_parts[:-1])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = output_dir / f"{rel_path_parts[-1]}.md"
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content.strip() + '\n')
    
    print(f"Saved markdown content to: {file_path}")
    return str(file_path)

def sanitize_filename(text: str) -> str:
    """
    Converts text into a filesystem-friendly filename.
    """
    safe_text = text.replace(' ', '_').replace('&', 'and').replace(':', '').replace('/', '_')
    # Remove any characters that are not alphanumeric, underscores, or hyphens
    safe_text = ''.join(c for c in safe_text if c.isalnum() or c == '_' or c == '-')
    return safe_text
