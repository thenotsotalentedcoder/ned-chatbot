"""
Gemini Client for CSIT RAG System
Updated for Google GenAI SDK (November 2025)
Model: gemini-2.5-flash
SDK: google.genai (new API)
"""

from google import genai
from typing import List, Dict, Any, Optional
import logging
import os
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class QueryAnalysis:
    """Structure for query analysis results"""
    intent: str  # academic_info, programs, faculty_info, events, admissions, research, etc.
    departments: List[str]  # CSIT, SE, CIS
    keywords: List[str]
    question_type: str  # factual, comparative, list, procedural
    confidence: float

@dataclass
class ResponseGeneration:
    """Structure for generated response"""
    content: str
    confidence: float
    sources_used: List[str]
    follow_up_questions: List[str]

class GeminiClient:
    """
    Client for Google Gemini API with key rotation support.
    Uses new google.genai SDK (2025) with gemini-2.5-flash model.
    """

    def __init__(self, api_keys: Optional[List[str]] = None):
        """
        Initialize Gemini client with API key rotation.

        Args:
            api_keys: Optional list of API keys. If not provided, loads from environment.
        """
        # Load API keys from environment if not provided
        if api_keys:
            self.api_keys = api_keys
        else:
            self.api_keys = self._load_api_keys_from_env()

        if not self.api_keys:
            raise ValueError("No valid Gemini API keys found. Set GEMINI_API_KEY_1, GEMINI_API_KEY_2, etc.")

        self.current_key_index = 0
        self.model_name = "gemini-2.5-flash"
        self.client = None

        logger.info(f"Loaded {len(self.api_keys)} API keys for rotation")
        self._initialize_client()

    def _load_api_keys_from_env(self) -> List[str]:
        """Load API keys from environment variables (GEMINI_API_KEY_1, etc.)"""
        keys = []
        for i in range(1, 20):  # Support up to 20 keys
            key = os.getenv(f'GEMINI_API_KEY_{i}')
            if key:
                keys.append(key)

        # Fallback to single key
        if not keys:
            single_key = os.getenv('GEMINI_API_KEY')
            if single_key:
                keys.append(single_key)

        return keys

    def _initialize_client(self):
        """Initialize Gemini client with current API key"""
        try:
            current_key = self.api_keys[self.current_key_index]

            # Set environment variable for the SDK
            os.environ['GEMINI_API_KEY'] = current_key

            # Initialize new SDK client
            self.client = genai.Client()

            logger.info(f"Gemini client initialized with key index {self.current_key_index} (model: {self.model_name})")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini client: {e}")
            raise

    def _rotate_api_key(self):
        """Rotate to next API key"""
        if len(self.api_keys) > 1:
            self.current_key_index = (self.current_key_index + 1) % len(self.api_keys)
            self._initialize_client()
            logger.info(f"Rotated to API key index {self.current_key_index}")
        else:
            logger.warning("Only one API key available, cannot rotate")

    def _make_request(self, prompt: str, max_retries: int = 3) -> str:
        """
        Make request to Gemini API with retry logic and key rotation.

        Args:
            prompt: The prompt to send
            max_retries: Maximum number of retry attempts

        Returns:
            Generated text response

        Raises:
            RuntimeError: If all retries fail
        """
        for attempt in range(max_retries):
            try:
                # Use new SDK method
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt
                )

                return response.text

            except Exception as e:
                logger.warning(f"Request attempt {attempt + 1} failed: {e}")

                if attempt < max_retries - 1:
                    # Rotate key and retry
                    self._rotate_api_key()
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    logger.error(f"All {max_retries} request attempts failed")
                    raise

        raise RuntimeError("Failed to make request after all retries")

    def analyze_query(self, query: str) -> QueryAnalysis:
        """
        Analyze user query to extract intent, departments, and metadata.

        Updated for CSIT department chatbot with SE/CIS academic support.

        Returns:
            QueryAnalysis with:
            - intent: academic_info, programs, faculty_info, events, etc.
            - departments: List of detected departments (CSIT, SE, CIS)
            - keywords: Extracted key terms
            - question_type: factual, comparative, list, procedural
            - confidence: Analysis confidence score
        """
        analysis_prompt = f"""Analyze this query about NED University departments:

Query: "{query}"

Identify:
1. Intent - Choose ONE from:
   - academic_info (courses/curriculum/syllabus)
   - programs (degree details/specializations)
   - faculty_info (professors/teachers)
   - events (hackathons/competitions)
   - admissions (requirements/application)
   - research (projects/publications/thesis)
   - facilities (labs/equipment)
   - policies (exam rules/grading/OBE)
   - general (department overview/contact)

2. Departments mentioned - Can be multiple from:
   - CSIT (Computer Science & IT)
   - SE (Software Engineering)
   - CIS (Computer Information Systems)

3. Key terms/topics from the query

4. Question type:
   - factual (specific facts)
   - comparative (comparing options)
   - list (requesting multiple items)
   - procedural (how-to/process)

Respond in this EXACT format (one line each):
INTENT: <intent>
DEPARTMENTS: <comma-separated list or "CSIT" as default>
KEYWORDS: <comma-separated keywords>
QUESTION_TYPE: <type>
"""

        try:
            response = self._make_request(analysis_prompt)
            return self._parse_query_analysis(response, query)

        except Exception as e:
            logger.error(f"Query analysis failed: {e}")
            # Return default analysis
            return QueryAnalysis(
                intent='general',
                departments=['CSIT'],
                keywords=query.split()[:5],
                question_type='factual',
                confidence=0.5
            )

    def _parse_query_analysis(self, response: str, original_query: str) -> QueryAnalysis:
        """Parse LLM response into QueryAnalysis structure."""
        lines = response.strip().split('\n')
        analysis = {
            'intent': 'general',
            'departments': [],
            'keywords': [],
            'question_type': 'factual'
        }

        for line in lines:
            if ':' not in line:
                continue

            key, value = line.split(':', 1)
            key = key.strip().upper()
            value = value.strip()

            if key == 'INTENT':
                analysis['intent'] = value.lower()
            elif key == 'DEPARTMENTS':
                if value.lower() != 'none':
                    analysis['departments'] = [d.strip() for d in value.split(',')]
            elif key == 'KEYWORDS':
                analysis['keywords'] = [k.strip() for k in value.split(',')]
            elif key == 'QUESTION_TYPE':
                analysis['question_type'] = value.lower()

        # Default to CSIT if no department detected
        if not analysis['departments']:
            analysis['departments'] = ['CSIT']

        return QueryAnalysis(
            intent=analysis['intent'],
            departments=analysis['departments'],
            keywords=analysis['keywords'],
            question_type=analysis['question_type'],
            confidence=0.85  # High confidence in analysis
        )

    def generate_response(
        self,
        query: str,
        context_documents: List[Dict[str, Any]],
        query_analysis: QueryAnalysis,
        system_prompt: str
    ) -> ResponseGeneration:
        """
        Generate response using retrieved context and query analysis.

        Args:
            query: User's question
            context_documents: Retrieved documents with content and metadata
            query_analysis: Analyzed query metadata
            system_prompt: System-level instructions for response generation

        Returns:
            ResponseGeneration with formatted response
        """
        # Format context from documents
        context_text = self._format_context_documents(context_documents)

        # Build response prompt
        response_prompt = f"""{system_prompt}

QUERY: {query}

CONTEXT FROM VERIFIED SOURCES:
{context_text}

QUERY ANALYSIS:
- Intent: {query_analysis.intent}
- Departments: {', '.join(query_analysis.departments)}
- Question Type: {query_analysis.question_type}

INSTRUCTIONS:
1. Use ONLY information from the provided context
2. Cite sources: "According to the CSIT department website..." or "Based on the [year] prospectus..."
3. Be friendly but professional and factual
4. If information is incomplete, acknowledge it gracefully and provide contact info
5. Keep length appropriate: 150-300 words for most queries, longer for course listings
6. For historical events, mention the year clearly

Generate response:"""

        try:
            response_content = self._make_request(response_prompt)

            # Generate follow-up questions
            follow_up_questions = self._generate_followup_questions(query, response_content, query_analysis)

            # Extract sources used
            sources_used = [
                doc['metadata'].get('chunk_id', 'unknown')
                for doc in context_documents
            ]

            return ResponseGeneration(
                content=response_content.strip(),
                confidence=0.85,
                sources_used=sources_used,
                follow_up_questions=follow_up_questions
            )

        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            return ResponseGeneration(
                content="I apologize, but I encountered an error generating a response. Please try again or contact the CSIT department office.",
                confidence=0.0,
                sources_used=[],
                follow_up_questions=[]
            )

    def _format_context_documents(self, documents: List[Dict[str, Any]]) -> str:
        """Format retrieved documents into context text for the LLM."""
        if not documents:
            return "No relevant context found."

        context_parts = []

        for i, doc in enumerate(documents, 1):
            metadata = doc.get('metadata', {})
            content = doc.get('document', '')

            # Format source information
            title = metadata.get('title', 'Unknown Document')
            category = metadata.get('category', 'N/A')
            departments = metadata.get('departments', [])

            context_part = f"""
--- Source {i}: {title} ---
Category: {category}
Departments: {', '.join(departments) if departments else 'N/A'}

Content:
{content[:1000]}...
"""
            context_parts.append(context_part.strip())

        return '\n\n'.join(context_parts)

    def _generate_followup_questions(
        self,
        query: str,
        response: str,
        analysis: QueryAnalysis
    ) -> List[str]:
        """Generate relevant follow-up questions."""
        followup_prompt = f"""Based on this conversation about NED University:

User Query: "{query}"
Intent: {analysis.intent}
Departments: {', '.join(analysis.departments)}

Response: "{response[:300]}..."

Suggest 3 relevant follow-up questions the user might want to ask.
Consider the intent and departments mentioned.

Format as:
1. Question one?
2. Question two?
3. Question three?
"""

        try:
            followup_response = self._make_request(followup_prompt)
            return self._parse_followup_questions(followup_response)
        except Exception as e:
            logger.warning(f"Follow-up generation failed: {e}")
            return []

    def _parse_followup_questions(self, response: str) -> List[str]:
        """Parse follow-up questions from LLM response."""
        lines = response.strip().split('\n')
        questions = []

        for line in lines:
            line = line.strip()
            # Look for numbered questions
            if line and (line[0].isdigit() or line.startswith('-')):
                # Remove numbering
                question = line.split('.', 1)[-1].strip()
                question = question.split(')', 1)[-1].strip()  # Handle "1)" format

                if question and len(question) > 10:  # Reasonable question length
                    questions.append(question)

        return questions[:3]  # Max 3 questions

# Global instance for reuse
_gemini_client = None

def get_gemini_client() -> GeminiClient:
    """
    Get or create the global Gemini client instance.
    Singleton pattern for efficient client reuse.
    """
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = GeminiClient()
    return _gemini_client
