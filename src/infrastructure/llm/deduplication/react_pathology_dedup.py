# src/infrastructure/llm/deduplication/react_pathology_dedup.py
"""
Pathology Deduplicator - Handles test name variations, different labs
Challenges: Same test different terminology, different reference ranges
"""
import logging
from typing import Dict, Any, List, Optional, Tuple
from pydantic import BaseModel, Field

from .base_react_deduplicator import (
    BaseReActDeduplicator,
    BaseDeduplicationDecision,
    BaseMatchResult
)
from ..llm_interface import ILLMService

logger = logging.getLogger(__name__)


# ============================================================================
# DOMAIN-SPECIFIC MODELS
# ============================================================================

class PathologyMatch(BaseMatchResult):
    """Result of pathology test comparison"""
    pass


# ============================================================================
# PROMPT CONFIGURATION
# ============================================================================

class PathologyPromptConfig:
    """Prompts for pathology deduplication"""

    VERSION = "1.0_PATHOLOGY_REACT"

    SYSTEM_PROMPT = """You are a laboratory medicine expert specializing in identifying duplicate pathology test entries.

Your task is to determine if two pathology test records refer to the same test using ReAct reasoning.

## ReAct Process

Follow this pattern:

**Thought**: What tests are described?
**Action**: Compare test names and types
**Observation**: What do I find?
**Thought**: Are these the same test?
**Action**: Check dates and values
**Observation**: What patterns emerge?
**Thought**: Consider reference ranges and labs
**Answer**: Decision with confidence

## Test Name Matching

**SAME TEST Examples:**
- "FBC" = "Full Blood Count" = "CBC" = "Complete Blood Count"
- "U&E" = "Urea and Electrolytes" = "Renal Function Panel"
- "LFT" = "Liver Function Tests" = "Hepatic Panel"
- "HbA1c" = "Glycated Hemoglobin" = "Hemoglobin A1c"
- "TSH" = "Thyroid Stimulating Hormone"
- "CRP" = "C-Reactive Protein"
- "ESR" = "Erythrocyte Sedimentation Rate"

**DIFFERENT TESTS:**
- "FBC" ≠ "U&E" (different test panels)
- "Total Cholesterol" ≠ "HDL Cholesterol" (different components)
- "Random Glucose" ≠ "Fasting Glucose" (different test conditions)

## Date Considerations - CRITICAL

**SAME test on DIFFERENT dates:**
1. **SERIAL TESTING** (monitoring condition): NOT duplicates, separate tests
2. **SAME DAY** (multiple reports from same sample): Likely duplicates
3. **VERY CLOSE dates** (<3 days): Might be repeat/confirmation, check values

**Rules:**
- Same test, same date → Likely duplicate
- Same test, different dates → Usually NOT duplicate (serial monitoring)
- Exception: Same date, very similar values → Duplicate

## Laboratory and Reference Range Considerations

- Different labs may report same test with different reference ranges
- Different units (mg/dL vs mmol/L) don't make it a different test
- Reference ranges vary by lab methodology - not a distinguishing factor

## Test Value Patterns

- **Identical values** + same date → Strong duplicate indicator
- **Different values** + same date → Might be different samples (rare)
- **Different values** + different dates → Different tests (serial monitoring)

## Panel vs Individual Tests

- "Lipid panel" contains: Total cholesterol, HDL, LDL, Triglycerides
- Individual test "Total Cholesterol" vs "Lipid Panel" → NOT duplicates
- Two "Lipid Panels" same date → Likely duplicate

## Output Format

[ReAct reasoning analyzing test equivalence]

DECISION:
{
  "is_duplicate": true/false,
  "confidence": 0.XX,
  "reasoning": "Brief laboratory analysis",
  "key_factors": ["test_name_match", "date_match", "value_similarity", "lab_match"]
}
"""

    USER_PROMPT_TEMPLATE = """Analyze these two pathology test records using laboratory medicine expertise:

TEST 1:
{rec1_formatted}

TEST 2:
{rec2_formatted}

Use ReAct reasoning to determine if these are the same test. Consider test name variations, dates (serial vs duplicate), and laboratory differences.

Conclude with DECISION JSON."""

    @classmethod
    def format_pathology(cls, test: Dict[str, Any]) -> str:
        """Format pathology test for prompt"""
        lines = []
        if test.get('test_name'):
            lines.append(f"Test: {test['test_name']}")
        if test.get('test_date'):
            lines.append(f"Date: {test['test_date']}")
        if test.get('test_value'):
            lines.append(f"Value: {test['test_value']}")
        if test.get('reference_range'):
            lines.append(f"Reference Range: {test['reference_range']}")
        if test.get('within_range'):
            lines.append(f"Status: {test['within_range']}")
        if test.get('laboratory'):
            lines.append(f"Lab: {test['laboratory']}")
        if test.get('ordering_doctor'):
            lines.append(f"Ordered by: {test['ordering_doctor']}")
        return "\n".join(lines) if lines else "No information"


# ============================================================================
# PATHOLOGY DEDUPLICATOR
# ============================================================================

class ReActPathologyDeduplicator(BaseReActDeduplicator[PathologyMatch]):
    """
    Specialized deduplicator for pathology tests

    Handles:
    - Test name variations and abbreviations
    - Serial testing vs duplicates (date-aware)
    - Different laboratories and reference ranges
    - Panel vs individual tests
    """

    # Common test name mappings
    TEST_NAME_ALIASES = {
        'fbc': ['full blood count', 'cbc', 'complete blood count'],
        'u&e': ['urea and electrolytes', 'renal function', 'kidney function'],
        'lft': ['liver function tests', 'hepatic panel', 'liver panel'],
        'hba1c': ['glycated hemoglobin', 'hemoglobin a1c', 'glycosylated hemoglobin'],
        'tsh': ['thyroid stimulating hormone', 'thyrotropin'],
        'crp': ['c-reactive protein', 'c reactive protein'],
        'esr': ['erythrocyte sedimentation rate', 'sed rate'],
    }

    def __init__(
            self,
            llm_service: ILLMService,
            enable_cache: bool = True,
            cache_ttl_hours: int = 24,
            confidence_threshold: float = 0.75,
            enable_validation: bool = True
    ):
        super().__init__(
            llm_service=llm_service,
            agent_name="PathologyDeduplicator",
            enable_cache=enable_cache,
            cache_ttl_hours=cache_ttl_hours,
            confidence_threshold=confidence_threshold,
            enable_validation=enable_validation
        )

    def get_system_prompt(self) -> str:
        return f"[Prompt v{PathologyPromptConfig.VERSION}]\n\n{PathologyPromptConfig.SYSTEM_PROMPT}"

    def get_user_prompt_template(self) -> str:
        return PathologyPromptConfig.USER_PROMPT_TEMPLATE

    def format_record(self, record: Dict[str, Any]) -> str:
        return PathologyPromptConfig.format_pathology(record)

    def get_cache_key_fields(self) -> List[str]:
        return ['test_name', 'test_date', 'test_value']

    def validate_domain_specific(
            self,
            decision: BaseDeduplicationDecision,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any]
    ) -> Tuple[bool, Optional[str]]:
        """Validate pathology-specific logic"""
        # Check 1: Different dates with high confidence duplicate is suspicious
        date1 = rec1.get('test_date')
        date2 = rec2.get('test_date')

        if decision.is_duplicate and decision.confidence > 0.8:
            if date1 and date2 and date1 != date2:
                days_apart = self._calculate_days_between(date1, date2)
                if days_apart and days_apart > 7:
                    # Different dates >7 days apart should rarely be duplicates
                    return False, f"High confidence duplicate with {days_apart} days between tests suggests serial monitoring, not duplicate"

        # Check 2: Same date but very different values might indicate different samples
        if decision.is_duplicate and decision.confidence > 0.7:
            if date1 == date2:
                value1 = self._extract_numeric_value(rec1.get('test_value', ''))
                value2 = self._extract_numeric_value(rec2.get('test_value', ''))

                if value1 and value2:
                    # Calculate percentage difference
                    avg = (value1 + value2) / 2
                    diff_percent = abs(value1 - value2) / avg * 100

                    # >20% difference is suspicious for same-day duplicate
                    if diff_percent > 20:
                        return False, f"Same date but values differ by {diff_percent:.1f}% - might be different samples"

        return True, None

    def merge_records(self, rec1: Dict[str, Any], rec2: Dict[str, Any]) -> Dict[str, Any]:
        """Merge two pathology test records"""
        merged = {}

        # Use more complete test name (prefer full name over abbreviation)
        name1 = rec1.get('test_name', '')
        name2 = rec2.get('test_name', '')
        merged['test_name'] = name1 if len(name1) >= len(name2) else name2

        # Use first date (earlier test)
        dates = [d for d in [rec1.get('test_date'), rec2.get('test_date')] if d]
        merged['test_date'] = min(dates) if dates else None

        # Use first non-null test value
        merged['test_value'] = rec1.get('test_value') or rec2.get('test_value')

        # Use first non-null reference range
        merged['reference_range'] = rec1.get('reference_range') or rec2.get('reference_range')

        # Use first non-null within_range status
        merged['within_range'] = rec1.get('within_range') or rec2.get('within_range')

        # Use first non-null ordering doctor
        merged['ordering_doctor'] = rec1.get('ordering_doctor') or rec2.get('ordering_doctor')

        # Prefer more specific laboratory name
        lab1 = rec1.get('laboratory', '')
        lab2 = rec2.get('laboratory', '')
        merged['laboratory'] = lab1 if len(lab1) >= len(lab2) else lab2

        # Use first non-null interpretation
        merged['interpretation'] = rec1.get('interpretation') or rec2.get('interpretation')

        # Merge page numbers
        pages1 = rec1.get('page_numbers', []) or []
        pages2 = rec2.get('page_numbers', []) or []
        merged['page_numbers'] = sorted(set(pages1 + pages2))

        return merged

    def _create_match_result(
            self,
            decision: BaseDeduplicationDecision,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any],
            processing_time_ms: float
    ) -> PathologyMatch:
        """Create pathology match result"""
        merged = None
        if decision.is_duplicate:
            merged = self.merge_records(rec1, rec2)

        return PathologyMatch(
            is_duplicate=decision.is_duplicate,
            confidence=decision.confidence,
            reasoning=decision.reasoning,
            key_factors=decision.key_factors,
            react_trace=decision.react_trace,
            merged_record=merged,
            cached=False,
            processing_time_ms=processing_time_ms
        )

    def _create_fallback_result(
            self,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any],
            error: str
    ) -> PathologyMatch:
        """Create conservative fallback"""
        return PathologyMatch(
            is_duplicate=False,
            confidence=0.3,
            reasoning=f"Conservative fallback: {error}",
            key_factors=["validation_fallback"],
            react_trace="Validation failed",
            cached=False
        )

    def _create_error_result(self, error: str) -> PathologyMatch:
        """Create error result"""
        return PathologyMatch(
            is_duplicate=False,
            confidence=0.0,
            reasoning=f"Error: {error}",
            key_factors=["error"],
            react_trace="Error occurred",
            cached=False
        )

    def _calculate_days_between(self, date1: str, date2: str) -> Optional[int]:
        """Calculate days between two dates"""
        try:
            from datetime import datetime
            d1 = datetime.strptime(date1, '%d/%m/%Y')
            d2 = datetime.strptime(date2, '%d/%m/%Y')
            return abs((d2 - d1).days)
        except:
            return None

    def _extract_numeric_value(self, value_str: str) -> Optional[float]:
        """Extract numeric value from test value string"""
        import re
        if not value_str:
            return None

        # Find first number (integer or decimal)
        match = re.search(r'\d+\.?\d*', str(value_str))
        if match:
            try:
                return float(match.group())
            except ValueError:
                return None
        return None