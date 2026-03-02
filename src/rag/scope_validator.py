"""
Scope Validator for CSIT Department Chatbot
Validates query scope and handles out-of-scope queries gracefully
Updated: November 2025
"""

from typing import Dict, List, Optional
import logging
from src.rag.prompts import get_out_of_scope_response, get_department_redirect_message

logger = logging.getLogger(__name__)

class ScopeValidator:
    """
    Validates if queries are within CSIT department scope.
    Handles SE/CIS academic-only boundary enforcement.
    """

    def __init__(self):
        """Initialize scope validator with pattern definitions"""

        # Keywords indicating out-of-scope queries
        self.out_of_scope_patterns = {
            'career_advice': [
                'job', 'salary', 'career', 'placement', 'company', 'hiring',
                'employment', 'intern', 'internship', 'market', 'scope',
                'pay', 'earn', 'income', 'package', 'offer', 'recruit'
            ],

            'program_comparison': [
                'better than', 'vs', 'versus', 'compare with', 'or',
                'which is better', 'best program', 'superior',
                'CSIT or SE', 'CSIT or CIS', 'SE or CSIT', 'CIS or CSIT',
                'should i choose', 'which should i', 'recommend'
            ],

            'other_universities': [
                'FAST', 'NUST', 'LUMS', 'IBA', 'Karachi University', 'KU',
                'Bahria', 'Iqra', 'Szabist', 'NUST', 'Ghulam Ishaq Khan',
                'GIK', 'COMSATS', 'Air University', 'PIEAS',
                'compared to FAST', 'NED vs FAST', 'better than NED'
            ]
        }

        # Valid intents for CSIT (all queries allowed)
        self.csit_valid_intents = [
            'academic_info', 'programs', 'faculty_info', 'events',
            'admissions', 'research', 'facilities', 'policies',
            'general', 'timetable'
        ]

        # Valid intents for SE/CIS (academic only)
        self.se_cis_valid_intents = [
            'academic_info'  # ONLY academic/curriculum queries
        ]

    def validate_scope(
        self,
        query: str,
        intent: str,
        departments: List[str]
    ) -> Dict[str, any]:
        """
        Validate if query is within allowed scope.

        Args:
            query: User's query string
            intent: Detected intent (academic_info, faculty_info, etc.)
            departments: List of detected departments (CSIT, SE, CIS)

        Returns:
            Dictionary with:
            - in_scope: bool
            - reason: str (if out of scope)
            - response: str (pre-generated response if out of scope)
        """

        # Step 1: Check for general out-of-scope patterns
        out_of_scope_check = self._check_out_of_scope_patterns(query)
        if not out_of_scope_check['in_scope']:
            return out_of_scope_check

        # Step 2: Validate department-specific scope
        dept_validation = self._validate_department_scope(intent, departments)
        if not dept_validation['in_scope']:
            return dept_validation

        # Step 3: All checks passed
        return {
            'in_scope': True,
            'reason': None,
            'response': None
        }

    def _check_out_of_scope_patterns(self, query: str) -> Dict[str, any]:
        """
        Check if query matches out-of-scope patterns with context awareness.

        Args:
            query: User's query string

        Returns:
            Validation result dictionary
        """
        query_lower = query.lower()

        # Academic context indicators (to avoid false positives)
        academic_indicators = [
            'course', 'curriculum', 'syllabus', 'semester', 'year',
            'subject', 'credit', 'teach', 'taught', 'program', 'study',
            'elective', 'specialization', 'track'
        ]
        has_academic_context = any(word in query_lower for word in academic_indicators)

        # Check career advice patterns (WITH CONTEXT CHECK)
        career_keywords = self.out_of_scope_patterns['career_advice']
        career_keyword_count = sum(1 for keyword in career_keywords if keyword in query_lower)

        if career_keyword_count > 0:
            # If query has academic context AND only 1 career keyword, likely academic
            # Example: "What courses prepare for AI jobs?" (academic, not career advice)
            if has_academic_context and career_keyword_count == 1:
                pass  # Don't flag as career advice
            # If 2+ career keywords OR no academic context, flag as career advice
            elif career_keyword_count >= 2 or not has_academic_context:
                logger.info(f"Query flagged as career advice: {query[:50]}...")
                return {
                    'in_scope': False,
                    'reason': 'career_advice',
                    'response': get_out_of_scope_response('career_advice')
                }

        # Check program comparison patterns (subjective comparisons)
        if any(keyword in query_lower for keyword in self.out_of_scope_patterns['program_comparison']):
            # Allow factual curriculum comparisons, block subjective "which is better"
            if any(word in query_lower for word in ['better', 'best', 'should i choose', 'recommend']):
                logger.info(f"Query flagged as subjective comparison: {query[:50]}...")
                return {
                    'in_scope': False,
                    'reason': 'program_comparison',
                    'response': get_out_of_scope_response('program_comparison')
                }

        # Check other universities
        if any(keyword in query_lower for keyword in self.out_of_scope_patterns['other_universities']):
            logger.info(f"Query flagged as other university: {query[:50]}...")
            return {
                'in_scope': False,
                'reason': 'other_universities',
                'response': get_out_of_scope_response('other_universities')
            }

        # All pattern checks passed
        return {'in_scope': True, 'reason': None, 'response': None}

    def _validate_department_scope(
        self,
        intent: str,
        departments: List[str]
    ) -> Dict[str, any]:
        """
        Validate scope based on department and intent.

        Args:
            intent: Query intent
            departments: List of departments

        Returns:
            Validation result dictionary
        """

        # If only CSIT, all intents are valid
        if departments == ['CSIT'] or 'CSIT' in departments and len(departments) == 1:
            return {'in_scope': True, 'reason': None, 'response': None}

        # Check SE department queries
        if 'SE' in departments:
            if intent not in self.se_cis_valid_intents:
                logger.info(f"SE query with non-academic intent: {intent}")
                return {
                    'in_scope': False,
                    'reason': 'se_non_academic',
                    'response': get_department_redirect_message('SE')
                }

        # Check CIS department queries
        if 'CIS' in departments:
            if intent not in self.se_cis_valid_intents:
                logger.info(f"CIS query with non-academic intent: {intent}")
                return {
                    'in_scope': False,
                    'reason': 'cis_non_academic',
                    'response': get_department_redirect_message('CIS')
                }

        # If CSIT is involved along with SE/CIS, allow the query
        # (CSIT can answer anything, SE/CIS just adds academic context)
        if 'CSIT' in departments:
            return {'in_scope': True, 'reason': None, 'response': None}

        # All checks passed
        return {'in_scope': True, 'reason': None, 'response': None}

    def is_academic_query(self, intent: str) -> bool:
        """
        Check if query is academic/curriculum related.

        Args:
            intent: Query intent

        Returns:
            True if academic query, False otherwise
        """
        return intent == 'academic_info'

    def get_allowed_intents_for_department(self, department: str) -> List[str]:
        """
        Get list of allowed intents for a specific department.

        Args:
            department: Department name (CSIT, SE, CIS)

        Returns:
            List of allowed intent strings
        """
        if department == 'CSIT':
            return self.csit_valid_intents
        elif department in ['SE', 'CIS']:
            return self.se_cis_valid_intents
        else:
            return []

    def should_redirect_to_department(
        self,
        intent: str,
        departments: List[str]
    ) -> Optional[str]:
        """
        Determine if query should be redirected to another department.

        Args:
            intent: Query intent
            departments: List of departments

        Returns:
            Department name to redirect to, or None if no redirect needed
        """
        # Check SE
        if 'SE' in departments and intent not in self.se_cis_valid_intents:
            return 'SE'

        # Check CIS
        if 'CIS' in departments and intent not in self.se_cis_valid_intents:
            return 'CIS'

        return None

# ============================================================================
# GLOBAL INSTANCE
# ============================================================================

_scope_validator = None

def get_scope_validator() -> ScopeValidator:
    """
    Get or create the global scope validator instance.
    Singleton pattern for efficient reuse.

    Returns:
        ScopeValidator instance
    """
    global _scope_validator
    if _scope_validator is None:
        _scope_validator = ScopeValidator()
    return _scope_validator
