# src/infrastructure/llm/deduplication/react_bps_factors_dedup.py
"""
BPS Factors Deduplicator - Handles biopsychosocial factor variations
Challenges: Same factor described differently, factor evolution over time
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

class BPSFactorMatch(BaseMatchResult):
    """Result of BPS factor comparison"""
    pass


# ============================================================================
# PROMPT CONFIGURATION
# ============================================================================

class BPSFactorPromptConfig:
    """Prompts for BPS factor deduplication"""

    VERSION = "1.0_BPS_REACT"

    SYSTEM_PROMPT = """You are a biopsychosocial assessment expert specializing in identifying duplicate BPS factor entries.

Your task is to determine if two BPS factor records refer to the same underlying factor using ReAct reasoning.

## ReAct Process

Follow this pattern:

**Thought**: What BPS factors are described?
**Action**: Compare factor types and categories
**Observation**: What do I find?
**Thought**: Are these the same factor?
**Action**: Check dates and impact descriptions
**Observation**: What patterns emerge?
**Thought**: Consider factor evolution
**Answer**: Decision with confidence

## Factor Category Matching

**THREE CATEGORIES:**
1. **BIOLOGICAL**: Physical health, pain, comorbidities, sleep, medication effects
2. **PSYCHOLOGICAL**: Mental health, stress, coping, motivation, beliefs, fears
3. **SOCIAL**: Employment, finances, relationships, support, living situation

## Same Factor Examples

**BIOLOGICAL:**
- "Chronic pain" = "Persistent pain" = "Ongoing pain condition"
- "Poor sleep quality" = "Sleep disturbance" = "Insomnia"
- "Obesity" = "Overweight" = "High BMI"

**PSYCHOLOGICAL:**
- "Depression" = "Low mood" = "Depressive symptoms"
- "Anxiety" = "Worry" = "Anxious thoughts"
- "Fear avoidance" = "Fear of movement" = "Kinesiophobia"

**SOCIAL:**
- "Financial stress" = "Money worries" = "Financial difficulties"
- "Job dissatisfaction" = "Work stress" = "Unhappy with employment"
- "Lack of support" = "Poor social support" = "Social isolation"

## Date Awareness - CRITICAL

**Factor evolution over time:**
1. **SAME FACTOR, DOCUMENTED AT DIFFERENT TIMES**: Likely duplicate if same underlying issue
2. **FACTOR CHANGE/IMPROVEMENT**: Documented progression (e.g., "severe depression" → "mild depression") = SAME FACTOR, changed status
3. **NEW FACTOR**: Different issue entirely

**Rules:**
- Same factor type + same time period → Duplicate
- Same factor type + documented change → SAME FACTOR (progression, NOT duplicate)
- Different factor types → NOT duplicate (even if related)

## Barrier vs Facilitator

**IMPORTANT**: Same underlying factor can be BOTH barrier and facilitator depending on context:
- "Good family support" = facilitator
- "Lack of family support" = barrier
These are OPPOSITE states of the SAME factor ("Family support")

**Rules:**
- Same factor, opposite states (good vs poor) → NOT duplicate, different states
- Same factor, same state (both barriers or both facilitators) → Likely duplicate

## Impact Assessment

- Same factor with different impact descriptions (mild vs severe) → Might be progression
- Factor documented at different times with changed severity → SAME FACTOR, progression

## Output Format

[ReAct reasoning analyzing factor equivalence]

DECISION:
{
  "is_duplicate": true/false,
  "confidence": 0.XX,
  "reasoning": "Brief BPS factor analysis",
  "key_factors": ["factor_type_match", "category_match", "temporal_relationship", "impact_consistency"]
}

## Example 1: Same Factor, Different Wording

Thought: Two BPS factors. First: "Financial stress" documented 10/03/2024, category: Social, barrier. Second: "Money worries" documented 10/03/2024, category: Social, barrier.
Action: Compare factor types
Observation: "Financial stress" and "Money worries" describe the same underlying issue - financial concerns.
Action: Compare categories
Observation: Both categorized as "Social" factors - correct categorization.
Action: Compare dates
Observation: Both documented 10/03/2024 - same date.
Action: Compare barrier/facilitator
Observation: Both marked as barriers.
Thought: Same underlying factor (financial concerns), same category, same date, both barriers. This is clearly the same factor described with different terminology.
Answer: DUPLICATE

DECISION:
{
  "is_duplicate": true,
  "confidence": 0.94,
  "reasoning": "Same factor (financial concerns), same category (Social), identical date, both barriers - just different wording (financial stress vs money worries)",
  "key_factors": ["factor_synonym", "category_match", "date_match", "same_barrier_status"]
}

## Example 2: Factor Progression (NOT Duplicate)

Thought: Two records: "Severe depression" psychological barrier, documented 01/02/2024, impact: severe. Second: "Mild depressive symptoms" psychological barrier, documented 01/05/2024, impact: mild.
Action: Compare factor types
Observation: Both relate to depression - same underlying condition.
Action: Compare dates
Observation: 01/02/2024 vs 01/05/2024 - 3 months apart.
Action: Compare severity
Observation: "Severe" changed to "Mild" - documented improvement.
Thought: This is the SAME factor (depression) but documented at two different time points showing progression/improvement. This is NOT a duplicate - it's tracking of the same factor's evolution. We should keep both to show the timeline.
Answer: NOT DUPLICATE (same factor, temporal progression)

DECISION:
{
  "is_duplicate": false,
  "confidence": 0.88,
  "reasoning": "Same underlying factor (depression) but documented 3 months apart with severity change (severe → mild) represents progression tracking, not duplicate",
  "key_factors": ["same_factor_type", "temporal_separation", "severity_change", "progression_tracking"]
}

## Example 3: Opposite States (NOT Duplicate)

Thought: Two records: "Good family support" social facilitator, documented 15/03/2024. Second: "Lack of family support" social barrier, documented 15/03/2024.
Action: Compare factor types
Observation: Both relate to "family support" - same underlying factor domain.
Action: Compare barrier/facilitator status
Observation: One is facilitator (good support), other is barrier (lack of support) - OPPOSITE states.
Action: Compare dates
Observation: Same date - 15/03/2024.
Thought: These describe opposite states of the same factor. This is contradictory information from the same date. This might be an error or different assessments, but they are NOT duplicates - they're conflicting assessments.
Answer: NOT DUPLICATE (opposite states)

DECISION:
{
  "is_duplicate": false,
  "confidence": 0.90,
  "reasoning": "Same factor domain (family support) but opposite states (good vs lack) on same date indicates conflicting assessments, not duplicate",
  "key_factors": ["same_factor_domain", "opposite_states", "facilitator_vs_barrier", "conflicting_assessment"]
}

## Example 4: Related but Different (NOT Duplicate)

Thought: Two records: "Job dissatisfaction" social barrier, documented 20/02/2024. Second: "Financial stress" social barrier, documented 20/02/2024.
Action: Compare factor types
Observation: "Job dissatisfaction" is about work satisfaction. "Financial stress" is about money concerns. Related but different factors.
Action: Check if one causes the other
Observation: Job dissatisfaction might contribute to financial stress (or vice versa), but they are distinct factors.
Thought: These are related social factors that might influence each other, but they are NOT the same factor. Job satisfaction and financial situation are separate BPS factors even though they may be correlated.
Answer: NOT DUPLICATE (related but distinct factors)

DECISION:
{
  "is_duplicate": false,
  "confidence": 0.92,
  "reasoning": "Both social barriers but distinct factors - job dissatisfaction vs financial stress are related but separate issues requiring different interventions",
  "key_factors": ["related_but_distinct", "same_category", "different_factor_types", "separate_interventions_needed"]
}
"""

    USER_PROMPT_TEMPLATE = """Analyze these two BPS factor records using biopsychosocial assessment expertise:

BPS FACTOR 1:
{rec1_formatted}

BPS FACTOR 2:
{rec2_formatted}

Use ReAct reasoning to determine if these are the same BPS factor. Consider factor synonyms, temporal relationships, progression vs duplication, and opposite states.

Conclude with DECISION JSON."""

    @classmethod
    def format_bps_factor(cls, factor: Dict[str, Any]) -> str:
        """Format BPS factor for prompt"""
        lines = []
        if factor.get('factor_type'):
            lines.append(f"Factor: {factor['factor_type']}")
        if factor.get('factor_category'):
            lines.append(f"Category: {factor['factor_category']}")
        if factor.get('description'):
            lines.append(f"Description: {factor['description']}")
        if factor.get('barrier_or_facilitator'):
            lines.append(f"Type: {factor['barrier_or_facilitator']}")
        if factor.get('impact_on_recovery'):
            lines.append(f"Impact: {factor['impact_on_recovery']}")
        if factor.get('impact_severity'):
            lines.append(f"Severity: {factor['impact_severity']}")
        if factor.get('first_documented_date'):
            lines.append(f"First Documented: {factor['first_documented_date']}")
        return "\n".join(lines) if lines else "No information"


# ============================================================================
# BPS FACTORS DEDUPLICATOR
# ============================================================================

class ReActBPSFactorsDeduplicator(BaseReActDeduplicator[BPSFactorMatch]):
    """
    Specialized deduplicator for BPS factors

    Handles:
    - Factor name variations and synonyms
    - Temporal progression vs duplication
    - Barrier vs facilitator states
    - Factor category consistency
    """

    # Common factor synonyms by category
    FACTOR_SYNONYMS = {
        'biological': {
            'chronic pain': ['persistent pain', 'ongoing pain'],
            'sleep problems': ['insomnia', 'poor sleep', 'sleep disturbance'],
            'obesity': ['overweight', 'high bmi'],
        },
        'psychological': {
            'depression': ['low mood', 'depressive symptoms'],
            'anxiety': ['worry', 'anxious thoughts'],
            'fear avoidance': ['fear of movement', 'kinesiophobia'],
        },
        'social': {
            'financial stress': ['money worries', 'financial difficulties'],
            'job dissatisfaction': ['work stress', 'unhappy with work'],
            'social isolation': ['lack of support', 'poor social support'],
        }
    }

    def __init__(
            self,
            llm_service: ILLMService,
            enable_cache: bool = True,
            cache_ttl_hours: int = 24,
            confidence_threshold: float = 0.70,
            enable_validation: bool = True
    ):
        super().__init__(
            llm_service=llm_service,
            agent_name="BPSFactorsDeduplicator",
            enable_cache=enable_cache,
            cache_ttl_hours=cache_ttl_hours,
            confidence_threshold=confidence_threshold,
            enable_validation=enable_validation
        )

    def get_system_prompt(self) -> str:
        return f"[Prompt v{BPSFactorPromptConfig.VERSION}]\n\n{BPSFactorPromptConfig.SYSTEM_PROMPT}"

    def get_user_prompt_template(self) -> str:
        return BPSFactorPromptConfig.USER_PROMPT_TEMPLATE

    def format_record(self, record: Dict[str, Any]) -> str:
        return BPSFactorPromptConfig.format_bps_factor(record)

    def get_cache_key_fields(self) -> List[str]:
        return ['factor_type', 'factor_category', 'barrier_or_facilitator']

    def validate_domain_specific(
            self,
            decision: BaseDeduplicationDecision,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any]
    ) -> Tuple[bool, Optional[str]]:
        """Validate BPS factor-specific logic"""
        # Check 1: Different categories should not be duplicates
        cat1 = rec1.get('factor_category', '').lower()
        cat2 = rec2.get('factor_category', '').lower()

        if decision.is_duplicate and decision.confidence > 0.7:
            if cat1 and cat2 and cat1 != cat2:
                return False, f"High confidence duplicate with different categories ({cat1} vs {cat2})"

        # Check 2: Opposite states (barrier vs facilitator) should not be duplicates
        state1 = rec1.get('barrier_or_facilitator', '').lower()
        state2 = rec2.get('barrier_or_facilitator', '').lower()

        if decision.is_duplicate and decision.confidence > 0.7:
            if ('barrier' in state1 and 'facilitator' in state2) or \
                    ('facilitator' in state1 and 'barrier' in state2):
                return False, "Opposite states (barrier vs facilitator) should not be duplicates"

        # Check 3: Large time gap with documented change might be progression
        date1 = rec1.get('first_documented_date')
        date2 = rec2.get('first_documented_date')

        if decision.is_duplicate and decision.confidence > 0.75:
            if date1 and date2:
                days_apart = self._calculate_days_between(date1, date2)
                if days_apart and days_apart > 60:
                    # Check if there's documented severity change
                    sev1 = rec1.get('impact_severity', '').lower()
                    sev2 = rec2.get('impact_severity', '').lower()
                    if sev1 and sev2 and sev1 != sev2:
                        return False, f"Factor documented {days_apart} days apart with severity change suggests progression, not duplicate"

        return True, None

    def merge_records(self, rec1: Dict[str, Any], rec2: Dict[str, Any]) -> Dict[str, Any]:
        """Merge two BPS factor records"""
        merged = {}

        # Use more detailed factor type (longer description)
        type1 = rec1.get('factor_type', '')
        type2 = rec2.get('factor_type', '')
        merged['factor_type'] = type1 if len(type1) >= len(type2) else type2

        # Use first non-null category
        merged['factor_category'] = rec1.get('factor_category') or rec2.get('factor_category')

        # Use more detailed description
        desc1 = rec1.get('description', '')
        desc2 = rec2.get('description', '')
        merged['description'] = desc1 if len(desc1) >= len(desc2) else desc2

        # Use first barrier/facilitator status
        merged['barrier_or_facilitator'] = rec1.get('barrier_or_facilitator') or rec2.get('barrier_or_facilitator')

        # Use more detailed impact description
        impact1 = rec1.get('impact_on_recovery', '')
        impact2 = rec2.get('impact_on_recovery', '')
        merged['impact_on_recovery'] = impact1 if len(impact1) >= len(impact2) else impact2

        # Use most severe impact severity
        severity_order = {'mild': 1, 'moderate': 2, 'severe': 3, 'Not stated': 0}
        sev1 = rec1.get('impact_severity', 'Not stated')
        sev2 = rec2.get('impact_severity', 'Not stated')

        sev1_val = severity_order.get(sev1.lower(), 0)
        sev2_val = severity_order.get(sev2.lower(), 0)
        merged['impact_severity'] = sev1 if sev1_val >= sev2_val else sev2

        # Use modifiable status (True if either is modifiable)
        mod1 = rec1.get('is_modifiable')
        mod2 = rec2.get('is_modifiable')
        merged['is_modifiable'] = mod1 or mod2 if (mod1 is not None or mod2 is not None) else None

        # Use earliest first documented date
        dates = [d for d in [rec1.get('first_documented_date'), rec2.get('first_documented_date')] if d]
        merged['first_documented_date'] = min(dates) if dates else None

        # Merge changes over time
        changes1 = rec1.get('changes_over_time', []) or []
        changes2 = rec2.get('changes_over_time', []) or []
        merged['changes_over_time'] = sorted(
            changes1 + changes2,
            key=lambda x: x.get('date', '9999-99-99')
        )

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
    ) -> BPSFactorMatch:
        """Create BPS factor match result"""
        merged = None
        if decision.is_duplicate:
            merged = self.merge_records(rec1, rec2)

        return BPSFactorMatch(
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
    ) -> BPSFactorMatch:
        """Create conservative fallback"""
        return BPSFactorMatch(
            is_duplicate=False,
            confidence=0.3,
            reasoning=f"Conservative fallback: {error}",
            key_factors=["validation_fallback"],
            react_trace="Validation failed",
            cached=False
        )

    def _create_error_result(self, error: str) -> BPSFactorMatch:
        """Create error result"""
        return BPSFactorMatch(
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