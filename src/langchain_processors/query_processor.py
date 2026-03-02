"""
Query processor for CSIT RAG system.
Handles query preprocessing and enhancement for hybrid architecture.
"""

import re
import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class ProcessedQuery:
    """Processed query with extracted metadata."""
    original_query: str
    enhanced_query: str
    detected_intent: str
    detected_departments: List[str]
    detected_specializations: List[str]   # NEW
    detected_emotions: List[str]
    extracted_concepts: List[str]
    question_type: str
    confidence: float

class QueryProcessor:
    """Processes and enhances queries for better retrieval."""
    
    def __init__(self):
        # Define intent patterns (CSIT department focused)
        self.intent_patterns = {
            'academic_info': [
                r'(courses?|subjects?|curriculum|credit hours?|semesters?|prospectus)',
                r'(teach|taught|syllabus|outline|structure|timetable)',
                r'(year courses|1st year|2nd year|3rd year|4th year|final year|third year|fourth year)',
                r'(electives?|specialisation|specialization|track courses|program courses)',
                r'(ai courses|cyber courses|ds courses|gaming courses|data science courses)',
                r'(compare.*courses|courses.*compare|versus courses|vs courses)'
            ],
            'student_activities': [
                r'(student club|clubs?|societies|student organization)',
                r'(koderz|cybersents|ai alliance|data insight|gameverse|ledger league|qubit)',
                r'(what clubs|all clubs|list of clubs|clubs at|clubs in)',
                r'(tell me about clubs|student activities|extracurricular)'
            ],
            'programs': [
                r'(program|degree|specialization|track|major)',
                r'(bs|ms|phd|bachelors|masters|doctorate)'
            ],
            'faculty_info': [
                r'(professor|teacher|faculty|instructor|lecturer|chairman)',
                r'(dr\.|prof\.|supervisor)',
                r'(who are|list of|all faculty|faculty members|faculty list)',
                r'(staff|department faculty|csit faculty|faculty at)'
            ],
            'events': [
                r'(event|hackathon|competition|koderz kombat|webkode)',
                r'(seminar|workshop|conference|sports fest|techfest|iconics)'
            ],
            'admissions': [
                r'(admission|merit|requirement|eligibility|apply)',
                r'(application|criteria|deadline|entry test)'
            ],
            'research': [
                r'(research|publication|thesis|fyp|dissertation)',
                r'(project|paper|journal|lab work)'
            ],
            'achievements': [
                r'(alumni|achievements?|accomplishments?|success|notable)',
                r'(shining stars?|graduates?|former students?)',
                r'(career paths?|where.*working|successful|placements?)'
            ],
            'facilities': [
                r'(lab|facility|resource|equipment|library)',
                r'(infrastructure|computer lab|workspace)'
            ],
            'policies': [
                r'(policy|rule|regulation|obe|grading|exam)',
                r'(attendance|assessment|rubric)'
            ],
            'general': [
                r'(what|how|why|when|where)',
                r'(tell|explain|describe|about)'
            ]
        }
        
        # Department detection (CSIT primary focus)
        self.department_patterns = {
            'CSIT': ['csit', 'computer science', 'cs', 'bcit', 'bs cs', 'bs computer science'],
            'SE': ['se', 'software engineering', 'software engineer', r'\bse\b'],
            'CIS': ['cis', 'computer engineering', 'ce', 'computer systems', 'computer information systems']
        }

        # 🔹 NEW: Specialization detection (improved patterns)
        self.specialization_patterns = {
            "Cybersecurity": [r'\bcyber\b', 'cybersecurity', 'cyber security', 'cyber track', 'information security'],
            "AI": [r'\bai\b', 'artificial intelligence', 'ai track', 'ai specialization', 'machine learning track'],
            "Data Science": ['data science', r'\bds\b', 'ds track', 'data analytics'],
            "Gaming & Animation": ['gaming', 'game dev', 'game development', 'animation', 'gaming and animation', 'ga track'],
            "General": ['general track', 'general path', 'standard path', 'no specialization', 'general cs', 'core cs', 'core computer science', 'standard cs', 'basic cs', 'common cs']
        }

        # Year-level patterns for smart defaulting
        self.year_patterns = {
            '1st': [r'\b1st\b', 'first year', 'year 1', 'year one'],
            '2nd': [r'\b2nd\b', 'second year', 'year 2', 'year two'],
            '3rd': [r'\b3rd\b', 'third year', 'year 3', 'year three'],
            '4th': [r'\b4th\b', 'fourth year', 'final year', 'year 4', 'year four', 'last year']
        }

        # 🔹 External universities (out-of-scope detection)
        self.external_universities = {
            'FAST': ['fast university', 'nufast', 'nu-fast', 'nu fast', r'\bfast\b'],
            'LUMS': ['lums', 'lahore university of management'],
            'NUST': ['nust', 'national university of science'],
            'IBA': ['iba karachi', 'iba sukkur', r'\biba\b'],
            'GIKI': ['giki', 'ghulam ishaq khan'],
            'COMSATS': ['comsats', 'ciit'],
            'UET': ['uet lahore', 'uet peshawar', 'uet taxila', r'\buet\b'],
            'SZABIST': ['szabist'],
            'Bahria': ['bahria university'],
            'Air University': ['air university'],
            'PIEAS': ['pieas'],
            'Karachi University': ['karachi university', 'ku'],
            'Punjab University': ['punjab university', 'pu lahore']
        }
        
        # Emotion detection
        self.emotion_patterns = {
            'worried': ['worry', 'worried', 'concern', 'concerned', 'anxiety', 'anxious'],
            'curious': ['curious', 'interest', 'interested', 'want to know'],
            'confused': ['confused', 'unclear', 'don\'t understand', 'complex'],
            'confident': ['confident', 'sure', 'certain', 'ready'],
            'neutral': []  # Default
        }
        
        # Concept extraction patterns
        self.concept_patterns = [
            'theory', 'theoretical', 'practical', 'hands-on',
            'curriculum', 'course', 'subject', 'lab',
            'career', 'job', 'employment', 'salary', 'company',
            'admission', 'merit', 'requirement', 'eligibility',
            'graduate', 'student', 'alumni', 'placement',
            'specialization'
        ]
    
    def process_query(self, query: str, conversation_history: Optional[List[Dict]] = None) -> ProcessedQuery:
        """Process and enhance a user query."""
        try:
            logger.info(f"Processing query: {query[:100]}...")
            
            # Clean the query
            cleaned_query = self._clean_query(query)
            
            # Extract metadata
            intent = self._detect_intent(cleaned_query)
            departments = self._detect_departments(cleaned_query)
            specializations = self._detect_specializations(cleaned_query)   # NEW
            emotions = self._detect_emotions(cleaned_query)
            concepts = self._extract_concepts(cleaned_query)
            question_type = self._classify_question_type(cleaned_query)
            
            # Enhance query with context
            enhanced_query = self._enhance_query(
                cleaned_query, intent, departments, concepts, conversation_history, specializations
            )
            
            # Calculate confidence
            confidence = self._calculate_confidence(intent, departments, concepts)
            
            processed = ProcessedQuery(
                original_query=query,
                enhanced_query=enhanced_query,
                detected_intent=intent,
                detected_departments=departments,
                detected_specializations=specializations,   # NEW
                detected_emotions=emotions,
                extracted_concepts=concepts,
                question_type=question_type,
                confidence=confidence
            )
            
            logger.info(f"Query processed - Intent: {intent}, Departments: {departments}, Specializations: {specializations}")
            return processed
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return ProcessedQuery(
                original_query=query,
                enhanced_query=query,
                detected_intent='general',
                detected_departments=[],
                detected_specializations=[],   # fallback
                detected_emotions=['neutral'],
                extracted_concepts=[],
                question_type='general',
                confidence=0.5
            )
    
    def _clean_query(self, query: str) -> str:
        """Clean and normalize the query."""
        cleaned = query.lower().strip()
        cleaned = re.sub(r'\s+', ' ', cleaned)
        return cleaned
    
    def _detect_intent(self, query: str) -> str:
        """
        Detect the intent of the query with priority ordering.
        Academic queries are prioritized over general queries.
        """
        # Priority order: specific intents first, general last
        priority_intents = [
            'academic_info',      # HIGHEST PRIORITY
            'student_activities',  # Student clubs (before programs to catch "clubs" before "program")
            'achievements',        # Alumni and achievements
            'programs',
            'faculty_info',
            'events',
            'admissions',
            'research',
            'facilities',
            'policies'
        ]

        # Check priority intents first
        for intent in priority_intents:
            if intent in self.intent_patterns:
                for pattern in self.intent_patterns[intent]:
                    if re.search(pattern, query, re.IGNORECASE):
                        return intent

        # Fallback to general if no specific intent matched
        return 'general'
    
    def _detect_departments(self, query: str) -> List[str]:
        """Detect mentioned departments."""
        detected = []
        for dept, patterns in self.department_patterns.items():
            for pattern in patterns:
                if re.search(rf"\b{re.escape(pattern.lower())}\b", query):
                    detected.append(dept)
                    break
        return list(set(detected))

    def _detect_specializations(self, query: str) -> List[str]:
        """
        Detect mentioned specializations.
        Smart logic: If asking about 3rd/4th year courses without mentioning
        a specific specialization, default to showing ALL options (don't filter).
        """
        detected = []
        query_lower = query.lower()

        # First, check if any specific specialization is mentioned
        for spec, patterns in self.specialization_patterns.items():
            for pattern in patterns:
                # Handle regex patterns (those starting with r'\b')
                if pattern.startswith(r'\b'):
                    if re.search(pattern, query_lower):
                        detected.append(spec)
                        break
                else:
                    # Simple substring match for non-regex patterns
                    if pattern in query_lower:
                        detected.append(spec)
                        break

        # Smart defaulting logic:
        # If query is about 3rd/4th year courses but NO specialization mentioned,
        # DON'T add "General" - let it retrieve from all specializations
        # This allows the user to see all options and choose

        # Check if query mentions 3rd/4th year
        is_upper_year_query = False
        for year in ['3rd', '4th']:
            if year in self.year_patterns:
                for pattern in self.year_patterns[year]:
                    if pattern.startswith(r'\b'):
                        if re.search(pattern, query_lower):
                            is_upper_year_query = True
                            break
                    else:
                        if pattern in query_lower:
                            is_upper_year_query = True
                            break

        # If it's an upper year query with NO detected specialization,
        # don't filter by specialization (return empty list)
        # This lets the retrieval return courses from ALL specializations
        if is_upper_year_query and not detected:
            logger.info(f"🎓 Upper year query without specialization - will show all options")
            return []  # Don't filter - show all

        return list(set(detected))

    def detect_out_of_scope(self, query: str) -> Dict[str, Any]:
        """Detect if query mentions external universities or out-of-scope topics."""
        query_lower = query.lower()

        # Check for external universities
        for university, patterns in self.external_universities.items():
            for pattern in patterns:
                # Handle regex patterns (those with \b)
                if pattern.startswith(r'\b'):
                    if re.search(pattern, query_lower):
                        return {
                            'is_out_of_scope': True,
                            'reason': 'external_university',
                            'entity': university
                        }
                # Handle simple string patterns
                elif pattern in query_lower:
                    return {
                        'is_out_of_scope': True,
                        'reason': 'external_university',
                        'entity': university
                    }

        # Query is in scope
        return {
            'is_out_of_scope': False,
            'reason': None,
            'entity': None
        }

    def _detect_emotions(self, query: str) -> List[str]:
        """Detect emotional context in the query."""
        detected = []
        for emotion, patterns in self.emotion_patterns.items():
            if emotion == 'neutral': continue
            if any(p.lower() in query for p in patterns):
                detected.append(emotion)
        return detected if detected else ['neutral']
    
    def _extract_concepts(self, query: str) -> List[str]:
        """Extract key concepts."""
        return [c for c in self.concept_patterns if c.lower() in query.lower()]
    
    def _classify_question_type(self, query: str) -> str:
        if re.search(r'\?', query):
            if re.search(r'^(what|how|why|when|where|which)', query, re.IGNORECASE):
                return 'informational'
            elif re.search(r'^(is|are|do|does|can|will)', query, re.IGNORECASE):
                return 'yes_no'
            else:
                return 'open_ended'
        return 'statement'
    
    def _enhance_query(self, query: str, intent: str, departments: List[str],
                      concepts: List[str], conversation_history: Optional[List[Dict]] = None,
                      specializations: Optional[List[str]] = None) -> str:
        """
        Enhance the query with additional context for better retrieval.
        This enhanced query is used for embedding generation to improve semantic matching.
        """
        # Start with original query
        enhanced_parts = [query]

        # Add department context for better matching
        if departments:
            dept_names = []
            for dept in departments:
                if dept == 'CSIT':
                    dept_names.append('Computer Science Information Technology BCIT')
                elif dept == 'SE':
                    dept_names.append('Software Engineering')
                elif dept == 'CIS':
                    dept_names.append('Computer Engineering Computer Information Systems')
            if dept_names:
                enhanced_parts.append(' '.join(dept_names))

        # Add specialization context for better matching
        if specializations:
            spec_expansions = []
            for spec in specializations:
                if spec == 'AI':
                    spec_expansions.append('Artificial Intelligence Machine Learning')
                elif spec == 'Cybersecurity':
                    spec_expansions.append('Cybersecurity Information Security Network Security')
                elif spec == 'Data Science':
                    spec_expansions.append('Data Science Data Analytics Big Data')
                elif spec == 'Gaming & Animation':
                    spec_expansions.append('Gaming Game Development Animation Graphics')
                else:
                    spec_expansions.append(spec)
            if spec_expansions:
                enhanced_parts.append(' '.join(spec_expansions))

        # Add intent-specific keywords for better matching
        intent_keywords = {
            'academic_info': 'courses curriculum syllabus subjects credit hours',
            'faculty_info': 'professor teacher instructor lecturer faculty staff members specialization education background PhD',
            'student_activities': 'student clubs societies organizations Koderz CyberSENTS AI Alliance Data Insight Gameverse Ledger League Qubits Qrew extracurricular activities',
            'achievements': 'alumni graduates achievements accomplishments success stories shining stars career placements notable former students',
            'events': 'event competition hackathon seminar workshop TechFest ICONICS SportsFest',
            'admissions': 'admission merit eligibility requirements criteria',
            'programs': 'program degree specialization track',
        }
        if intent in intent_keywords:
            enhanced_parts.append(intent_keywords[intent])

        # For comprehensive faculty queries, add specific boost keywords
        if intent == 'faculty_info':
            comprehensive_patterns = ['all faculty', 'faculty members', 'list of', 'who are', 'faculty list', 'tell me about faculty']
            if any(pattern in query.lower() for pattern in comprehensive_patterns):
                enhanced_parts.append('Chairman Professors Associate Professors Assistant Professors Lecturers CSIT Department NEDUET')

        # Add conversation context for continuity
        if conversation_history:
            recent = self._extract_conversation_context(conversation_history)
            if recent:
                enhanced_parts.append(' '.join(recent[:3]))

        # Combine all parts
        enhanced = ' '.join(enhanced_parts)

        # Add metadata tags for logging (not used in embedding)
        metadata_tags = f" [Intent: {intent}]"
        if departments:
            metadata_tags += f" [Departments: {', '.join(departments)}]"
        if specializations:
            metadata_tags += f" [Specializations: {', '.join(specializations)}]"

        logger.info(f"Enhanced query: {enhanced[:150]}... {metadata_tags}")

        return enhanced
    
    def _extract_conversation_context(self, history: List) -> List[str]:
        """Extract relevant context from conversation history."""
        context_topics = []
        for interaction in history[-3:]:
            if isinstance(interaction, dict):
                query = interaction.get('query', '')
                context_topics.extend(self._extract_concepts(query)[:2])
                context_topics.extend(self._detect_departments(query))
        return list(set(context_topics))[:5]
    
    def _calculate_confidence(self, intent: str, departments: List[str], concepts: List[str]) -> float:
        confidence = 0.5
        if intent != 'general': confidence += 0.2
        if departments: confidence += 0.15 * len(departments)
        if concepts: confidence += 0.1 * min(len(concepts), 3)
        return min(confidence, 1.0)
    
    def get_query_suggestions(self, query: str) -> List[str]:
        """Generate contextual query suggestions based on processed query."""
        processed = self.process_query(query)
        suggestions = []

        # CSIT-focused suggestions
        if processed.detected_intent == 'academic_info':
            suggestions.extend([
                "What are the specializations available in CSIT?",
                "Show me the course structure for AI track",
                "What electives can I choose in 3rd year?"
            ])
        elif processed.detected_intent == 'programs':
            suggestions.extend([
                "What's the difference between AI and Data Science specializations?",
                "Tell me about MS programs in CSIT",
                "What are the admission requirements for PhD?"
            ])
        elif processed.detected_intent == 'faculty_info':
            suggestions.extend([
                "Who are the professors in CSIT department?",
                "What research areas does the faculty focus on?",
                "Who is the department chairman?"
            ])
        elif processed.detected_intent == 'events':
            suggestions.extend([
                "What is Koderz Kombat competition?",
                "Tell me about recent hackathons",
                "When is the next CSIT event?"
            ])
        return suggestions[:3]

    def is_se_cis_academic_query(self, processed: ProcessedQuery) -> bool:
        """
        Check if query is about SE/CIS academics (allowed).

        Args:
            processed: ProcessedQuery object

        Returns:
            True if SE/CIS academic query, False otherwise
        """
        has_se_cis = any(dept in processed.detected_departments for dept in ['SE', 'CIS'])
        is_academic = processed.detected_intent == 'academic_info'

        return has_se_cis and is_academic

    def should_redirect_to_department(self, processed: ProcessedQuery) -> Optional[str]:
        """
        Determine if query should be redirected to another department.

        Args:
            processed: ProcessedQuery object

        Returns:
            Department name to redirect to, or None
        """
        # SE non-academic query
        if 'SE' in processed.detected_departments and processed.detected_intent != 'academic_info':
            return 'SE'

        # CIS non-academic query
        if 'CIS' in processed.detected_departments and processed.detected_intent != 'academic_info':
            return 'CIS'

        return None
