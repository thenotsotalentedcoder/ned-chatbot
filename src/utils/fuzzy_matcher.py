"""
Fuzzy matching utilities for faculty names and other entities.
"""

import logging
from typing import List, Dict, Tuple, Optional
from rapidfuzz import fuzz, process

logger = logging.getLogger(__name__)

class FuzzyMatcher:
    """Fuzzy matcher for names and entities."""

    def __init__(self, threshold: float = 70.0):
        """
        Initialize fuzzy matcher.

        Args:
            threshold: Minimum similarity score (0-100) to consider a match
        """
        self.threshold = threshold

    def match_faculty_name(self, query_name: str, faculty_list: List[str]) -> List[Tuple[str, float]]:
        """
        Match a query name against a list of faculty names using fuzzy matching.

        Args:
            query_name: The name to search for (can be partial)
            faculty_list: List of full faculty names

        Returns:
            List of (matched_name, score) tuples, sorted by score descending
        """
        if not query_name or not faculty_list:
            return []

        # Clean query name
        query_clean = self._clean_name(query_name)

        matches = []

        for faculty_name in faculty_list:
            # Calculate similarity scores using multiple methods
            scores = []

            # Method 1: Token set ratio (good for partial names)
            score1 = fuzz.token_set_ratio(query_clean, faculty_name.lower())
            scores.append(score1)

            # Method 2: Partial ratio (good for substring matching)
            score2 = fuzz.partial_ratio(query_clean, faculty_name.lower())
            scores.append(score2)

            # Method 3: Token sort ratio (good for reordered names)
            score3 = fuzz.token_sort_ratio(query_clean, faculty_name.lower())
            scores.append(score3)

            # Use the maximum score
            max_score = max(scores)

            if max_score >= self.threshold:
                matches.append((faculty_name, max_score))

        # Sort by score descending
        matches.sort(key=lambda x: x[1], reverse=True)

        logger.info(f"Fuzzy matched '{query_name}' -> {len(matches)} results")
        return matches

    def expand_query_with_matches(self, query: str, faculty_names: List[str]) -> str:
        """
        Expand query by adding full names of detected faculty members.

        Args:
            query: Original query
            faculty_names: List of all faculty names to match against

        Returns:
            Expanded query with full faculty names added
        """
        # Extract potential name mentions from query
        potential_names = self._extract_potential_names(query)

        if not potential_names:
            return query

        # Match each potential name
        expansions = []
        for potential_name in potential_names:
            matches = self.match_faculty_name(potential_name, faculty_names)
            if matches:
                # Add top match's full name
                full_name = matches[0][0]
                expansions.append(full_name)
                logger.info(f"Expanding '{potential_name}' -> '{full_name}'")

        if expansions:
            # Add expansions to query
            expanded = f"{query} {' '.join(expansions)}"
            return expanded

        return query

    def _clean_name(self, name: str) -> str:
        """Clean and normalize a name for matching."""
        # Remove titles
        name = name.lower()
        titles = ['dr', 'dr.', 'prof', 'prof.', 'engr', 'engr.', 'mr', 'mr.', 'ms', 'ms.', 'mrs', 'mrs.']
        for title in titles:
            name = name.replace(title, '')

        # Remove extra whitespace
        name = ' '.join(name.split())

        return name.strip()

    def _extract_potential_names(self, query: str) -> List[str]:
        """
        Extract potential faculty names from query.
        Looks for patterns like "Dr. [Name]" or capitalized words.
        """
        import re

        potential_names = []

        # Pattern 1: Title + Name (e.g., "Dr. Mubashir", "Prof. Khan")
        title_pattern = r'(?:dr\.?|prof\.?|engr\.?)\s+([a-z]+(?:\s+[a-z]+)*)'
        matches = re.findall(title_pattern, query, re.IGNORECASE)
        potential_names.extend(matches)

        # Pattern 2: Capitalized words (likely names)
        # Look for 2-3 consecutive capitalized words
        cap_pattern = r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b'
        matches = re.findall(cap_pattern, query)
        potential_names.extend(matches)

        # Pattern 3: Common name keywords
        name_keywords = ['mubashir', 'najeed', 'shariq', 'raheela', 'murk', 'maria',
                         'usman', 'khan', 'asif', 'siddiqui', 'marvi', 'ahmed']
        query_lower = query.lower()
        for keyword in name_keywords:
            if keyword in query_lower:
                potential_names.append(keyword)

        # Remove duplicates and clean
        potential_names = list(set(potential_names))
        potential_names = [self._clean_name(n) for n in potential_names if len(n) > 2]

        return potential_names

    def match_best(self, query: str, candidates: List[str]) -> Optional[Tuple[str, float]]:
        """
        Find the best match for a query from a list of candidates.

        Args:
            query: Query string
            candidates: List of candidate strings

        Returns:
            (best_match, score) tuple or None if no match above threshold
        """
        if not query or not candidates:
            return None

        result = process.extractOne(
            query.lower(),
            [c.lower() for c in candidates],
            scorer=fuzz.token_set_ratio
        )

        if result and result[1] >= self.threshold:
            # Return original candidate (not lowercased)
            best_match = candidates[result[2]]
            return (best_match, result[1])

        return None


# Global instance
_fuzzy_matcher = None

def get_fuzzy_matcher(threshold: float = 70.0) -> FuzzyMatcher:
    """Get or create global fuzzy matcher instance."""
    global _fuzzy_matcher
    if _fuzzy_matcher is None:
        _fuzzy_matcher = FuzzyMatcher(threshold)
    return _fuzzy_matcher
