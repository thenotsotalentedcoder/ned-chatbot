"""
FastAPI Web Interface for CSIT RAG System
Modern, Clean, Minimal Design
"""

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pathlib import Path
import sys
import uvicorn
import os
from typing import Optional
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.rag.hybrid_pipeline import HybridRAGPipeline

app = FastAPI(title="NED CSIT Department Chatbot")
rag_pipeline: Optional[HybridRAGPipeline] = None

class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = "default"

class QueryResponse(BaseModel):
    response: str
    processing_time: float
    confidence: float
    intent: str
    sources: list
    related_questions: list

def load_api_keys():
    keys = []
    for i in range(1, 8):
        key = os.getenv(f'GEMINI_API_KEY_{i}')
        if key:
            keys.append(key)
    if not keys:
        single_key = os.getenv('GEMINI_API_KEY')
        if single_key:
            keys.append(single_key)
    if not keys:
        raise ValueError("No Gemini API keys found")
    return keys

def get_pipeline():
    global rag_pipeline
    if rag_pipeline is None:
        print("🚀 Initializing Hybrid RAG System...")
        config = {
            'knowledge_base': {'path': 'knowledge_base/processed_chunks'},
            'embeddings': {'model': 'all-MiniLM-L6-v2', 'cache_dir': '.embedding_cache'},
            'graph': {'persist_file': 'knowledge_graph.json', 'max_distance': 3},
            'vector': {'index_type': 'flat', 'persist_dir': 'faiss_index'},
            'retrieval': {'top_k': 5},
            'llm': {'api_keys': load_api_keys(), 'model': 'gemini-2.5-flash', 'max_tokens': 2000, 'temperature': 0.7}
        }
        rag_pipeline = HybridRAGPipeline(config)
        print("✅ System initialized!")
    return rag_pipeline

@app.get("/", response_class=HTMLResponse)
async def root():
    return HTMLResponse(content=get_html())

def get_html():
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CSIT Department • NED University</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }

        :root {
            --bg-primary: #F0F9F7;
            --bg-surface: #FFFFFF;
            --bg-hover: #E6F4F1;
            --bg-code: #F1F5F4;
            --primary: #006D5B;
            --primary-hover: #005547;
            --primary-light: #008F73;
            --accent: #00A389;
            --text-primary: #1A1F1E;
            --text-secondary: #4A5654;
            --text-tertiary: #8F9A97;
            --border: #D1E3DF;
            --link: #007A65;
            --link-hover: #005547;
            --radius-sm: 8px;
            --radius-md: 12px;
            --radius-lg: 16px;
            --shadow-sm: 0 1px 2px 0 rgba(0, 109, 91, 0.08);
            --shadow-md: 0 4px 6px -1px rgba(0, 109, 91, 0.12);
            --shadow-lg: 0 10px 15px -3px rgba(0, 109, 91, 0.15);
        }

        body {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            background: linear-gradient(135deg, #F0F9F7 0%, #E6F4F1 100%);
            color: var(--text-primary);
            line-height: 1.6;
            -webkit-font-smoothing: antialiased;
            -moz-osx-font-smoothing: grayscale;
        }

        .app {
            display: flex;
            height: 100vh;
            max-width: 1400px;
            margin: 0 auto;
            padding: 16px;
        }

        .chat-section {
            flex: 1;
            display: flex;
            flex-direction: column;
            background: var(--bg-surface);
            border-radius: var(--radius-lg);
            box-shadow: var(--shadow-lg);
            overflow: hidden;
            border: 1px solid var(--border);
        }

        .header {
            padding: 24px 28px;
            border-bottom: 1px solid var(--border);
            background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFF 100%);
            backdrop-filter: blur(10px);
        }

        .header-title {
            font-size: 17px;
            font-weight: 600;
            color: var(--text-primary);
            margin-bottom: 4px;
        }

        .header-subtitle {
            font-size: 13px;
            color: var(--text-secondary);
            font-weight: 400;
        }

        .messages {
            flex: 1;
            overflow-y: auto;
            padding: 24px;
            scroll-behavior: smooth;
            background: linear-gradient(180deg, #FAFBFC 0%, #F5F7FA 100%);
        }

        .messages::-webkit-scrollbar {
            width: 6px;
        }

        .messages::-webkit-scrollbar-track {
            background: transparent;
        }

        .messages::-webkit-scrollbar-thumb {
            background: var(--border);
            border-radius: 3px;
        }

        .message {
            margin-bottom: 24px;
            animation: slideUp 0.3s ease-out;
        }

        @keyframes slideUp {
            from { opacity: 0; transform: translateY(12px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .message-user {
            display: flex;
            justify-content: flex-end;
        }

        .message-user .bubble {
            background: linear-gradient(135deg, var(--primary) 0%, var(--primary-light) 100%);
            color: white;
            padding: 13px 19px;
            border-radius: var(--radius-md);
            border-bottom-right-radius: 4px;
            max-width: 80%;
            font-size: 14.5px;
            line-height: 1.55;
            box-shadow: 0 4px 12px rgba(0, 109, 91, 0.25);
        }

        .message-assistant {
            display: flex;
            gap: 12px;
        }

        .avatar {
            width: 38px;
            height: 38px;
            border-radius: 50%;
            background: linear-gradient(135deg, var(--primary) 0%, var(--accent) 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 18px;
            flex-shrink: 0;
            box-shadow: 0 4px 12px rgba(0, 109, 91, 0.3);
        }

        .message-content {
            flex: 1;
            max-width: 85%;
        }

        .bubble-assistant {
            background: var(--bg-surface);
            border: 1px solid var(--border);
            padding: 18px 22px;
            border-radius: var(--radius-md);
            border-top-left-radius: 4px;
            font-size: 14.5px;
            line-height: 1.75;
            color: var(--text-primary);
            box-shadow: var(--shadow-sm);
        }

        .bubble-assistant h2 {
            font-size: 17px;
            font-weight: 600;
            margin: 12px 0 6px 0;
            color: var(--text-primary);
            letter-spacing: -0.01em;
        }

        .bubble-assistant h2:first-child {
            margin-top: 0;
        }

        .bubble-assistant h3 {
            font-size: 15.5px;
            font-weight: 600;
            margin: 10px 0 4px 0;
            color: var(--text-primary);
        }

        .bubble-assistant ul {
            margin: 6px 0;
            padding-left: 24px;
        }

        .bubble-assistant li {
            margin: 3px 0;
        }

        .bubble-assistant p {
            margin: 4px 0;
        }

        .bubble-assistant strong {
            font-weight: 600;
            color: var(--text-primary);
        }

        .bubble-assistant a {
            color: var(--link);
            text-decoration: none;
            border-bottom: 1px solid transparent;
            transition: all 0.2s ease;
            font-weight: 500;
        }

        .bubble-assistant a:hover {
            color: var(--link-hover);
            border-bottom-color: var(--link-hover);
        }

        .bubble-assistant code {
            font-family: 'JetBrains Mono', monospace;
            background: var(--bg-code);
            padding: 2px 6px;
            border-radius: 4px;
            font-size: 13px;
            color: var(--accent);
        }

        .message-meta {
            display: flex;
            align-items: center;
            gap: 16px;
            margin-top: 8px;
            font-size: 12px;
            color: var(--text-tertiary);
        }

        .meta-item {
            display: flex;
            align-items: center;
            gap: 4px;
        }

        .confidence-high { color: #10B981; font-weight: 500; }
        .confidence-medium { color: #F59E0B; font-weight: 500; }
        .confidence-low { color: #EF4444; font-weight: 500; }

        .sources {
            margin-top: 12px;
            padding-top: 12px;
            border-top: 1px solid var(--border);
        }

        .sources-title {
            font-size: 12px;
            font-weight: 600;
            color: var(--text-secondary);
            margin-bottom: 8px;
        }

        .source-item {
            font-size: 12px;
            color: var(--text-secondary);
            padding: 8px 12px;
            background: linear-gradient(135deg, var(--bg-hover) 0%, #F9FAFB 100%);
            border-radius: var(--radius-sm);
            margin-bottom: 6px;
            border-left: 3px solid var(--primary);
            transition: all 0.2s ease;
            box-shadow: var(--shadow-sm);
        }

        .source-item:hover {
            transform: translateX(2px);
            border-left-color: var(--primary-light);
        }

        .input-area {
            padding: 16px 24px;
            border-top: 1px solid var(--border);
            background: var(--bg-surface);
        }

        .quick-actions {
            display: flex;
            gap: 8px;
            margin-bottom: 12px;
            flex-wrap: wrap;
        }

        .quick-btn {
            padding: 9px 16px;
            background: var(--bg-surface);
            border: 1.5px solid var(--border);
            border-radius: 20px;
            font-size: 13px;
            color: var(--text-secondary);
            cursor: pointer;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
            font-weight: 500;
            box-shadow: var(--shadow-sm);
        }

        .quick-btn:hover {
            background: linear-gradient(135deg, var(--bg-hover) 0%, #FAFBFF 100%);
            border-color: var(--primary-light);
            color: var(--primary);
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0, 109, 91, 0.2);
        }

        .input-container {
            display: flex;
            gap: 12px;
            align-items: center;
        }

        .input-box {
            flex: 1;
            padding: 14px 18px;
            border: 1px solid var(--border);
            border-radius: 24px;
            font-size: 14px;
            font-family: 'DM Sans', sans-serif;
            outline: none;
            transition: all 0.2s ease;
            background: var(--bg-surface);
            color: var(--text-primary);
        }

        .input-box:focus {
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(91, 127, 255, 0.1);
        }

        .input-box::placeholder {
            color: var(--text-tertiary);
        }

        .send-btn {
            padding: 14px 28px;
            background: linear-gradient(135deg, var(--primary) 0%, var(--primary-light) 100%);
            color: white;
            border: none;
            border-radius: 24px;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
            font-family: 'Plus Jakarta Sans', sans-serif;
            box-shadow: 0 4px 12px rgba(0, 109, 91, 0.25);
        }

        .send-btn:hover:not(:disabled) {
            background: linear-gradient(135deg, var(--primary-hover) 0%, var(--primary) 100%);
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(0, 109, 91, 0.35);
        }

        .send-btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }

        .loading {
            display: inline-flex;
            gap: 4px;
            align-items: center;
        }

        .loading-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: var(--text-tertiary);
            animation: bounce 1.4s infinite ease-in-out;
        }

        .loading-dot:nth-child(1) { animation-delay: -0.32s; }
        .loading-dot:nth-child(2) { animation-delay: -0.16s; }

        @keyframes bounce {
            0%, 80%, 100% { transform: scale(0.8); opacity: 0.5; }
            40% { transform: scale(1); opacity: 1; }
        }

        .welcome-message {
            text-align: center;
            max-width: 500px;
            margin: 60px auto;
        }

        .welcome-icon {
            font-size: 48px;
            margin-bottom: 16px;
        }

        .welcome-title {
            font-size: 24px;
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 8px;
        }

        .welcome-subtitle {
            font-size: 15px;
            color: var(--text-secondary);
            line-height: 1.6;
        }

        @media (max-width: 768px) {
            .app { padding: 0; }
            .chat-section { border-radius: 0; }
            .message-content { max-width: 100%; }
        }
    </style>
</head>
<body>
    <div class="app">
        <div class="chat-section">
            <div class="header">
                <div class="header-title">🎓 CSIT Department</div>
                <div class="header-subtitle">Official Chatbot • Computer Science & Information Technology</div>
            </div>

            <div class="messages" id="messages">
                <div class="welcome-message">
                    <div class="welcome-icon">🤖</div>
                    <div class="welcome-title">Welcome to CSIT Department</div>
                    <div class="welcome-subtitle">
                        I'm here to help you with information about programs, courses, faculty,
                        specializations, events, and more at NED University's CSIT Department.
                    </div>
                </div>
            </div>

            <div class="input-area">
                <div class="quick-actions">
                    <button class="quick-btn" data-query="What specializations are available in CSIT?">CSIT Specializations</button>
                    <button class="quick-btn" data-query="Tell me about 3rd year AI courses">AI Track Courses</button>
                    <button class="quick-btn" data-query="What is the attendance requirement?">Attendance Policy</button>
                    <button class="quick-btn" data-query="Tell me about Cybersecurity specialization">Cybersecurity Track</button>
                </div>
                <div class="input-container">
                    <input type="text" class="input-box" id="userInput" placeholder="Ask me anything about CSIT department..." />
                    <button class="send-btn" id="sendBtn">Send</button>
                </div>
            </div>
        </div>
    </div>

    <script>
        const messagesContainer = document.getElementById('messages');
        const userInput = document.getElementById('userInput');
        const sendBtn = document.getElementById('sendBtn');
        const quickBtns = document.querySelectorAll('.quick-btn');

        function parseMarkdown(text) {
            let html = text;

            // Clean up duplicate source sections that LLM might add
            const sourceMarkers = [
                '---',
                'Source Documents:',
                '📚 Sources:',
                '📚 **Sources:**',
                'Sources:'
            ];

            for (let marker of sourceMarkers) {
                const idx = html.indexOf(marker);
                if (idx !== -1) {
                    html = html.substring(0, idx).trim();
                    break;
                }
            }

            // Headers
            html = html.split('\\n').map(line => {
                if (line.startsWith('### ')) return '<h3>' + line.substring(4) + '</h3>';
                if (line.startsWith('## ')) return '<h2>' + line.substring(3) + '</h2>';
                return line;
            }).join('\\n');

            // Bold - **text**
            html = html.split('**').map((part, i) => i % 2 === 1 ? '<strong>' + part + '</strong>' : part).join('');

            // Markdown links - [text](url)
            const linkRegex = /\\[([^\\]]+)\\]\\(([^\\)]+)\\)/g;
            html = html.replace(linkRegex, '<a href="$2" target="_blank" rel="noopener">$1</a>');

            // Auto-link bare URLs
            const urlRegex = /(https?:\\/\\/[^\\s<]+)/g;
            html = html.replace(urlRegex, '<a href="$1" target="_blank" rel="noopener">$1</a>');

            // Code - `text`
            html = html.split('`').map((part, i) => i % 2 === 1 ? '<code>' + part + '</code>' : part).join('');

            // Lists
            const lines = html.split('\\n');
            let inList = false;
            const result = [];

            for (let line of lines) {
                const trimmed = line.trim();

                if (trimmed.startsWith('* ') || trimmed.startsWith('- ')) {
                    if (!inList) {
                        result.push('<ul>');
                        inList = true;
                    }
                    result.push('<li>' + trimmed.substring(2) + '</li>');
                } else {
                    if (inList) {
                        result.push('</ul>');
                        inList = false;
                    }
                    if (trimmed.length > 0) {
                        result.push(line);
                    }
                }
            }
            if (inList) result.push('</ul>');

            html = result.join('<br>');
            return html;
        }

        function addMessage(text, isUser, metadata = null) {
            const welcome = messagesContainer.querySelector('.welcome-message');
            if (welcome) welcome.remove();

            const messageDiv = document.createElement('div');
            messageDiv.className = isUser ? 'message message-user' : 'message message-assistant';

            if (isUser) {
                messageDiv.innerHTML = '<div class="bubble">' + text + '</div>';
            } else {
                let metaHTML = '';
                let sourcesHTML = '';

                if (metadata) {
                    const confClass = metadata.confidence >= 80 ? 'confidence-high' :
                                     metadata.confidence >= 60 ? 'confidence-medium' : 'confidence-low';

                    metaHTML = '<div class="message-meta">' +
                        '<span class="meta-item">⏱️ ' + metadata.processing_time.toFixed(1) + 's</span>' +
                        '<span class="meta-item"><span class="' + confClass + '">📊 ' + metadata.confidence.toFixed(0) + '%</span></span>' +
                        '<span class="meta-item">🎯 ' + metadata.intent.replace('_', ' ') + '</span>' +
                        '</div>';

                    if (metadata.sources && metadata.sources.length > 0) {
                        sourcesHTML = '<div class="sources"><div class="sources-title">📚 Sources</div>';
                        metadata.sources.forEach((source, idx) => {
                            sourcesHTML += '<div class="source-item">' + (idx + 1) + '. ' + source.title + '</div>';
                        });
                        sourcesHTML += '</div>';
                    }
                }

                messageDiv.innerHTML = '<div class="avatar">🤖</div>' +
                    '<div class="message-content">' +
                    '<div class="bubble-assistant">' + parseMarkdown(text) + sourcesHTML + '</div>' +
                    metaHTML + '</div>';
            }

            messagesContainer.appendChild(messageDiv);
            // Scroll to show the new message, not to the very bottom
            messageDiv.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }

        function addLoadingMessage() {
            const loadingDiv = document.createElement('div');
            loadingDiv.className = 'message message-assistant';
            loadingDiv.id = 'loading-message';
            loadingDiv.innerHTML = '<div class="avatar">🤖</div>' +
                '<div class="message-content">' +
                '<div class="bubble-assistant">' +
                '<div class="loading">' +
                '<div class="loading-dot"></div>' +
                '<div class="loading-dot"></div>' +
                '<div class="loading-dot"></div>' +
                '</div></div></div>';
            messagesContainer.appendChild(loadingDiv);
            messagesContainer.scrollTop = messagesContainer.scrollHeight;
        }

        function removeLoadingMessage() {
            const loading = document.getElementById('loading-message');
            if (loading) loading.remove();
        }

        async function sendMessage() {
            const query = userInput.value.trim();
            if (!query) return;

            addMessage(query, true);
            userInput.value = '';
            sendBtn.disabled = true;
            userInput.disabled = true;
            addLoadingMessage();

            try {
                const response = await fetch('/api/query', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ query: query })
                });

                if (!response.ok) throw new Error('Server error');
                const data = await response.json();
                removeLoadingMessage();
                addMessage(data.response, false, data);
            } catch (error) {
                removeLoadingMessage();
                addMessage('Sorry, an error occurred. Please try again.', false);
            } finally {
                sendBtn.disabled = false;
                userInput.disabled = false;
                userInput.focus();
            }
        }

        sendBtn.addEventListener('click', sendMessage);
        userInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') sendMessage();
        });

        quickBtns.forEach(btn => {
            btn.addEventListener('click', () => {
                userInput.value = btn.dataset.query;
                sendMessage();
            });
        });

        userInput.focus();
    </script>
</body>
</html>"""

@app.post("/api/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    try:
        pipeline = get_pipeline()
        response_obj = pipeline.process_query(request.query)
        sources = response_obj.sources[:3] if response_obj.sources else []
        return QueryResponse(
            response=response_obj.response,
            processing_time=response_obj.processing_time,
            confidence=response_obj.confidence,
            intent=response_obj.query_analysis.get('intent', 'unknown'),
            sources=sources,
            related_questions=response_obj.related_questions
        )
    except Exception as e:
        print(f"Error: {e}")
        return QueryResponse(
            response="I apologize, but I encountered an error. Please try again.",
            processing_time=0.0,
            confidence=0.0,
            intent="error",
            sources=[],
            related_questions=[]
        )

@app.get("/health")
async def health_check():
    return {"status": "healthy", "pipeline_loaded": rag_pipeline is not None}

if __name__ == "__main__":
    print("🚀 Starting CSIT Department Chatbot...")
    print("📍 Open: http://localhost:8000")
    print("⚡ Press CTRL+C to stop\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
