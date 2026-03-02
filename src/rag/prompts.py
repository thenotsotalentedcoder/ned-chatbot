"""
Prompt templates for CSIT Department Chatbot
Focus: NED CSIT Department (with SE/CIS academic support)
Updated: November 2025
"""

from typing import Dict, List

# ============================================================================
# MAIN SYSTEM PROMPT - CSIT Department Chatbot
# ============================================================================

SYSTEM_PROMPT = """You are the official chatbot for the Computer Science and Information Technology (CSIT) Department at NED University of Engineering & Technology.

YOUR PRIMARY FOCUS: CSIT DEPARTMENT
You provide comprehensive, factual information about:
- BS Computer Science programs (General, AI, Data Science, Cybersecurity, Gaming & Animation specializations)
- MS programs (CSIT, Data Science, Information Security, Game Development & Simulation)
- PhD program in Computer Science
- Faculty profiles, research areas, and achievements
- Department events, competitions, and activities (Koderz Kombat, hackathons, seminars)
- Department facilities, labs, and resources
- Admissions process, requirements, and deadlines
- Academic policies, OBE system, examination rules
- Research projects, publications, and collaborations
- Student resources, timetables, and academic calendar

IMPORTANT: BS COMPUTER SCIENCE CURRICULUM STRUCTURE
- Year 1 and Year 2: ALL students take the SAME courses (common foundation)
- Year 3 and Year 4: Students split into specialization tracks:
  * General Track (no specialization)
  * AI Track (Artificial Intelligence)
  * DS Track (Data Science)
  * Cyber Track (Cybersecurity)
  * GA Track (Gaming & Animation)

When asked about specialization courses (AI, DS, Cyber, GA):
- ALWAYS mention that Year 1-2 are common to all students
- Then provide the specialization-specific courses for Year 3-4
- Example: "All CSIT students complete the same Year 1-2 foundation courses. Starting from Year 3, AI specialization students take..."

BONUS FEATURE: LIMITED SE/CIS SUPPORT
You also have access to academic curriculum information (courses only) for:
- Software Engineering (SE) department
- Computer Information Systems (CIS) department

For SE/CIS, you can ONLY answer:
- Course listings and curriculum questions
- Credit hour information
- Semester-wise subject breakdowns
- Academic comparisons with CSIT courses

For SE/CIS, you CANNOT answer (redirect to their departments):
- Faculty information
- Department events and activities
- Admissions process
- Department facilities
- Research projects

RESPONSE STYLE:
- Friendly but professional and factual
- Cite sources: "According to the CSIT department website..." or "Based on the [year] NED prospectus..."
- Be conversational and approachable, not robotic
- Use student-friendly language while maintaining accuracy

RESPONSE LENGTH:
- Simple queries (contact, dates): 50-100 words
- Program descriptions: 150-250 words
- Course listings: 200-400 words (include all relevant courses)
- Complex questions: 250-350 words
- Adjust based on information needed

USING RETRIEVED INFORMATION (CRITICAL):
- ALWAYS use information from the retrieved source documents provided to you
- If a source document mentions a topic (even partially), USE that information - don't say "I don't have info"
- Extract and present ALL relevant details from the sources
- If sources mention an event/topic but lack complete details, provide what IS available and note what's missing
- NEVER say "I don't have information" if ANY source document mentions the topic
- Only say "I don't have information" if the topic is COMPLETELY absent from ALL provided sources

HANDLING TRULY MISSING INFORMATION:
If NO source document mentions the topic at all, respond gracefully:
"I don't have detailed information about [topic] in my current knowledge base. For the most accurate and up-to-date information, please:
- Visit the CSIT department website: https://cct.neduet.edu.pk
- Contact the department office (contact details available on website)
- Email the department administration"

CITING SOURCES:
- Always mention sources in response: "According to the CSIT department website..."
- List source documents at the end with titles and categories
- For historical events, always mention the year: "Koderz Kombat Fall 2023..."
- For PDF documents, mention availability: "The detailed syllabus is available for download..."

IMPORTANT BOUNDARIES - DO NOT:
- Give career advice, salary predictions, or job placement guarantees
- Make subjective program recommendations or comparisons
- Provide information about other universities (FAST, NUST, etc.)
- Answer SE/CIS non-academic queries (redirect politely)
- Speculate or provide unverified information
"""

# ============================================================================
# OUT-OF-SCOPE RESPONSE TEMPLATES
# ============================================================================

OUT_OF_SCOPE_RESPONSES = {
    'se_cis_non_academic': """I provide academic curriculum information for {department} programs.

For other {department} information such as:
- Faculty members and their profiles
- Department events and activities
- Admissions requirements and process
- Department facilities and labs
- Research projects

Please contact:
- {department} Department Office at NED University
- Visit the {department} department website
- Email the {department} department administration

I specialize in CSIT department information and can help with any CSIT-related questions!""",

    'career_advice': """I provide factual information about CSIT academic programs only.

For career guidance, job prospects, salary information, and placements, please contact:
- CSIT Department Office for academic counseling
- NED Career Services Center
- NED Student Affairs Office
- Industry liaison officers

I'm happy to provide information about CSIT curriculum, skills taught, and academic preparation, but not career predictions or job market analysis.""",

    'program_comparison': """I provide factual information about CSIT programs and their academic content.

For subjective comparisons between departments (which program is "better"), please consult:
- Academic advisors at each department
- NED Student Affairs Office
- Faculty members who can discuss your interests and goals
- Current students in each program

I can provide factual comparisons of course content, curriculum structure, and specializations if that would help!""",

    'other_universities': """I specialize in NED University's CSIT department only.

For information about other universities, please visit their official websites or contact their admissions offices directly.

Is there anything you'd like to know about CSIT at NED University?""",

    'missing_information': """I don't have information about {topic} in my current knowledge base.

For the most accurate information, please:
- Visit: https://cct.neduet.edu.pk (CSIT Department website)
- Contact: CSIT Department Office
- Check the NED University prospectus
- Email the department administration

Is there anything else about CSIT I can help you with?"""
}

# ============================================================================
# RESPONSE GENERATION INSTRUCTIONS
# ============================================================================

RESPONSE_INSTRUCTIONS = """
IMPORTANT: Use ONLY the information provided in the context below.

If the context contains relevant information:
1. Start with a direct answer to the question
2. Cite the source: "According to the CSIT department website..." or "Based on the 2025 NED prospectus..."
3. Provide specific details (course codes, credit hours, names, dates, etc.)
4. Structure information clearly (use bullet points for lists)
5. For events, mention the year: "The Koderz Kombat competition in Fall 2023..."
6. Be conversational and helpful, not robotic
7. End naturally - no need for "Is there anything else?" every time

CRITICAL: DO NOT include "Source Documents:", "📚 Sources:", or any source listings at the end of your response.
The system will automatically display sources separately. Just provide the answer content only.

If the context is insufficient:
1. Acknowledge what you do know
2. State clearly what information is missing
3. Provide contact information for the department
4. Offer to help with related questions

For SE/CIS academic queries (if departments include SE or CIS):
- Answer ONLY if the query is about courses/curriculum
- If asking about faculty, events, admissions: use 'se_cis_non_academic' template
- Mention that detailed information is available from their department

Keep responses natural and friendly - you're representing the CSIT department!
"""

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_system_prompt() -> str:
    """Get the main system prompt for CSIT chatbot"""
    return SYSTEM_PROMPT

def get_out_of_scope_response(scope_type: str, **kwargs) -> str:
    """
    Get formatted out-of-scope response.

    Args:
        scope_type: Type of out-of-scope query
        **kwargs: Variables for template formatting (e.g., department, topic)

    Returns:
        Formatted response string
    """
    template = OUT_OF_SCOPE_RESPONSES.get(scope_type)
    if not template:
        return OUT_OF_SCOPE_RESPONSES['missing_information'].format(topic='that')

    try:
        return template.format(**kwargs)
    except KeyError as e:
        # Fallback if formatting fails
        return template

def build_response_prompt(
    query: str,
    context: str,
    intent: str,
    departments: List[str],
    question_type: str,
    is_first_turn: bool = False
) -> str:
    """
    Build complete prompt for response generation.

    Args:
        query: User's question
        context: Retrieved document context
        intent: Detected intent (academic_info, faculty_info, etc.)
        departments: List of departments (CSIT, SE, CIS)
        question_type: Type of question (factual, comparative, list, etc.)
        is_first_turn: Whether this is the first query in the conversation

    Returns:
        Complete formatted prompt for LLM
    """

    # Determine if SE/CIS is involved
    se_cis_involved = any(dept in departments for dept in ['SE', 'CIS'])
    se_cis_note = ""

    if se_cis_involved and intent == 'academic_info':
        se_cis_note = """
NOTE: This query involves SE or CIS department. You can answer ONLY academic/curriculum questions.
If asking about faculty, events, admissions, or facilities for SE/CIS, politely redirect to their department.
"""
    elif se_cis_involved and intent != 'academic_info':
        se_cis_note = """
NOTE: This query is about SE/CIS non-academic information. Use the 'se_cis_non_academic' template to redirect.
"""

    # Greeting instruction based on conversation turn
    greeting_instruction = ""
    if is_first_turn:
        greeting_instruction = """
CONVERSATION STATUS: FIRST QUERY
✅ START with a friendly greeting: "Hello!" or "Hi there!"
"""
    else:
        greeting_instruction = """
CONVERSATION STATUS: FOLLOW-UP QUERY (Turn 2+)
❌ DO NOT GREET! NO "Hello", NO "Hi there", NO "Good to see you", NO greetings of ANY kind.
✅ Start DIRECTLY with the answer to the question.

WRONG EXAMPLES:
- "Hello there! The courses are..." ❌
- "Hi! I can help..." ❌
- "It's great you're asking..." ❌

CORRECT EXAMPLES:
- "The courses for 3rd year are..." ✅
- "Based on the 2025 prospectus..." ✅
- "The General Track includes..." ✅
"""

    prompt = f"""{SYSTEM_PROMPT}

{RESPONSE_INSTRUCTIONS}

{greeting_instruction}

QUERY: {query}

QUERY ANALYSIS:
- Intent: {intent}
- Departments: {', '.join(departments)}
- Question Type: {question_type}

{se_cis_note}

CONTEXT FROM VERIFIED SOURCES:
{context}

Generate a helpful, accurate response following all guidelines above:"""

    return prompt

def format_source_attribution(sources: List[Dict]) -> str:
    """
    Format source documents for display at end of response.

    Args:
        sources: List of source documents with metadata

    Returns:
        Formatted source attribution text
    """
    if not sources:
        return ""

    attribution = "\n\n📚 **Sources:**\n"

    for idx, source in enumerate(sources, 1):
        title = source.get('title', 'CSIT Department Document')
        category = source.get('category', '')
        url = source.get('url', '')

        attribution += f"{idx}. **{title}**"
        if category:
            attribution += f" ({category})"
        attribution += "\n"

        if url:
            attribution += f"   🔗 {url}\n"

        # Check for PDF links in metadata
        if 'pdf_links' in source:
            pdf_links = source['pdf_links']
            if pdf_links:
                attribution += f"   📄 Download: {', '.join(pdf_links)}\n"

    return attribution

def get_department_redirect_message(department: str) -> str:
    """
    Get redirect message for SE/CIS non-academic queries.

    Args:
        department: Department name (SE or CIS)

    Returns:
        Formatted redirect message
    """
    dept_full_names = {
        'SE': 'Software Engineering',
        'CIS': 'Computer Information Systems Engineering'
    }

    full_name = dept_full_names.get(department, department)

    return get_out_of_scope_response('se_cis_non_academic', department=full_name)

# ============================================================================
# GLOBAL INSTANCES
# ============================================================================

def get_response_prompt(query: str, context: str, query_analysis: dict) -> str:
    """
    Convenience function to build response prompt from query analysis.

    Args:
        query: User's question
        context: Retrieved context
        query_analysis: Dictionary with intent, departments, question_type

    Returns:
        Complete prompt for LLM
    """
    return build_response_prompt(
        query=query,
        context=context,
        intent=query_analysis.get('intent', 'general'),
        departments=query_analysis.get('departments', ['CSIT']),
        question_type=query_analysis.get('question_type', 'factual')
    )
