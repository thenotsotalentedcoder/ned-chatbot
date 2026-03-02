"""
Recursively crawls a site starting from a root URL, using Crawl4AI's arun_many and a memory-adaptive dispatcher.
At each depth, all internal links are discovered and crawled in parallel, up to a specified depth, with deduplication.
Usage: Set the start URL and max_depth in main(), then run as a script.
"""
import asyncio
import os
import json
import httpx
from urllib.parse import urldefrag, urlparse
from crawl4ai import (
    AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode,
    MemoryAdaptiveDispatcher
)

WEBSITE_KB_DIR =  "../website_kb"

def save_to_kb(url: str, content: str | bytes, metadata: dict, is_binary: bool = False):
    parsed_url = urlparse(url)
    path_segments = [seg for seg in parsed_url.path.split('/') if seg]
    
    # Create a directory structure based on the URL path
    # e.g., https://cct.neduet.edu.pk/aboutus -> website_kb/cct.neduet.edu.pk/aboutus/
    # If the path is just '/', it will become website_kb/cct.neduet.edu.pk/
    
    # If path_segments is empty, it means we are at the root, so we should use a default
    if not path_segments:
        # Use a more descriptive name for the root, or just the hostname
        # For example, "index" or use the hostname directly for the directory
        # Let's use 'index' as the file name, and the hostname as the directory.
        relative_dir = os.path.join(WEBSITE_KB_DIR, parsed_url.hostname)
        file_name_base = "index"
    else:
        # For paths like /aboutus, the last segment becomes the file name base.
        # The directory should be for the preceding segments.
        file_name_base = path_segments[-1] # e.g., 'aboutus'
        dir_segments = path_segments[:-1] # e.g., [] for /aboutus, ['programmes'] for /programmes/undergraduate
        
        # Join hostname with directory segments
        relative_dir = os.path.join(WEBSITE_KB_DIR, parsed_url.hostname, *dir_segments)

    os.makedirs(relative_dir, exist_ok=True)
    
    # Sanitize file name base to avoid issues with special characters in file paths
    # Replace invalid characters with underscores. This is a basic sanitization.
    sanitized_file_name_base = "".join([c if c.isalnum() else "_" for c in file_name_base])
    
    if is_binary:
        file_extension = os.path.splitext(parsed_url.path)[1]
        content_file_path = os.path.join(relative_dir, f"{sanitized_file_name_base}{file_extension}")
        mode = "wb"
    else:
        content_file_path = os.path.join(relative_dir, f"{sanitized_file_name_base}.md")
        mode = "w"


    if is_binary:
        with open(content_file_path, mode) as f:
            f.write(content)
    else:
        with open(content_file_path, mode, encoding="utf-8") as f:
            # Add metadata as YAML front matter to markdown files
            front_matter = "---\n" + json.dumps(metadata, indent=4) + "\n---\n"
            f.write(front_matter)
            f.write(content)

    if is_binary:
        metadata_file_path = os.path.join(relative_dir, f"{sanitized_file_name_base}.json")
        with open(metadata_file_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)
        print(f"Saved: {content_file_path} and {metadata_file_path}")
    else:
        print(f"Saved: {content_file_path}")


async def crawl_recursive_batch(start_urls, max_depth=3, max_concurrent=10):
    browser_config = BrowserConfig(headless=True, verbose=False)
    run_config = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        stream=False
    )
    dispatcher = MemoryAdaptiveDispatcher(
        memory_threshold_percent=70.0,      # Don't exceed 70% memory usage
        check_interval=1.0,                 # Check memory every second
        max_session_permit=max_concurrent   # Max parallel browser sessions
    )

    # Track visited URLs to prevent revisiting and infinite loops (ignoring fragments)
    visited = set()
    def normalize_url(url):
        # Remove fragment (part after #)
        return urldefrag(url)[0]
    current_urls = set([normalize_url(u) for u in start_urls])

    async with AsyncWebCrawler(config=browser_config) as crawler:
        for depth in range(max_depth):
            print(f"\n=== Crawling Depth {depth+1} ===")
            urls_to_crawl_html = []
            urls_to_crawl_binary = []

            for url in current_urls:
                norm_url = normalize_url(url)
                if norm_url not in visited:
                    if any(norm_url.lower().endswith(ext) for ext in ['.pdf', '.docx', '.pptx']):
                        urls_to_crawl_binary.append(norm_url)
                    else:
                        urls_to_crawl_html.append(norm_url)

            if not urls_to_crawl_html and not urls_to_crawl_binary:
                break

            # Process HTML URLs
            if urls_to_crawl_html:
                results = await crawler.arun_many(
                    urls=urls_to_crawl_html,
                    config=run_config,
                    dispatcher=dispatcher
                )

                next_level_urls = set()

                for result in results:
                    norm_url = normalize_url(result.url)
                    visited.add(norm_url)  # Mark as visited (no fragment)
                    if result.success:
                        print(f"[OK] {result.url} | Markdown: {len(result.markdown) if result.markdown else 0} chars")
                        # Save content and metadata
                        metadata = {"url": result.url, "depth": depth, "type": "html"}
                        if result.markdown:
                            save_to_kb(result.url, result.markdown, metadata, is_binary=False)

                        # Collect all new internal links for the next depth
                        for link in result.links.get("internal", []):
                            next_url = normalize_url(link["href"])
                            if next_url not in visited:
                                next_level_urls.add(next_url)
                    else:
                        print(f"[ERROR] {result.url}: {result.error_message}")
            
            # Process Binary URLs
            for url in urls_to_crawl_binary:
                norm_url = normalize_url(url)
                visited.add(norm_url)
                try:
                    async with httpx.AsyncClient() as client:
                        response = await client.get(norm_url, follow_redirects=True, timeout=30.0)
                        response.raise_for_status() # Raise an exception for HTTP errors
                    
                    print(f"[OK] {norm_url} | Binary Content: {len(response.content)} bytes")
                    metadata = {"url": norm_url, "depth": depth, "type": "binary"}
                    save_to_kb(norm_url, response.content, metadata, is_binary=True)

                except httpx.HTTPStatusError as e:
                    print(f"[ERROR] {norm_url}: HTTP error {e.response.status_code}")
                except httpx.RequestError as e:
                    print(f"[ERROR] {norm_url}: Request error {e}")
                except Exception as e:
                    print(f"[ERROR] {norm_url}: Unexpected error {e}")

            current_urls = next_level_urls

if __name__ == "__main__":
    asyncio.run(crawl_recursive_batch(["https://cct.neduet.edu.pk/"], max_depth=4, max_concurrent=10))