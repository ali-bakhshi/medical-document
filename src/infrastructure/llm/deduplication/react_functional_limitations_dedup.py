# src/infrastructure/llm/deduplication/react_functional_limitations_dedup.py
"""
Functional Limitations Deduplicator - Handles activity assessment variations
Challenges: Same activity different wording, performance level synonyms, temporal assessments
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

class FunctionalLimitationMatch(BaseMatchResult):
    """Result of functional limitation comparison"""
    pass


# ============================================================================
# PROMPT CONFIGURATION
# ============================================================================

class FunctionalLimitationPromptConfig:
    """Prompts for functional limitation deduplication"""

    VERSION = "1.0_FUNCTIONAL_REACT"

    SYSTEM_PROMPT = """You are a functional capacity assessment expert specializing in identifying duplicate activity limitation entries.

Your task is to determine if two functional limitation records refer to the same activity assessment using ReAct reasoning.

## ReAct Process

Follow this pattern:

**Thought**: What activities are being assessed?
**Action**: Compare activity names and types
**Observation**: What do I find?
**Thought**: Are these the same activity?
**Action**: Check performance levels and dates
**Observation**: What patterns emerge?
**Thought**: Consider assessment progression vs duplication
**Answer**: Decision with confidence

## Activity Types

**PHYSICAL ACTIVITIES:**
- Standing, Walking, Bending, Kneeling, Squatting
- Sitting, Driving
- Lifting (<5kg, 5-15kg, >15kg)
- Carrying (<5kg, 5-15kg, >15kg)
- Manual dexterity, Typing, Phone use
- Reaching, Climbing, Crawling
- Leaving the house

**PSYCHOLOGICAL ACTIVITIES:**
- Concentration, Focus, Attention
- Motivation, Drive
- Memory, Recall
- Energy, Fatigue levels
- Social interaction, Communication
- Problem solving, Decision making
- Retention of information, Learning

## Activity Name Matching - CRITICAL

**SAME ACTIVITY Examples:**
- "Standing" = "Ability to stand" = "Standing tolerance"
- "Lifting <5kg" = "Lifting light objects" = "Lifting up to 5 kilograms"
- "Concentration" = "Ability to concentrate" = "Focusing"
- "Social interaction" = "Socializing" = "Interacting with others"
- "Walking" = "Ambulation" = "Mobility on foot"

**DIFFERENT ACTIVITIES:**
- "Standing" ≠ "Walking" (different activities)
- "Lifting <5kg" ≠ "Lifting 5-15kg" (different weight categories)
- "Concentration" ≠ "Memory" (different cognitive functions)

## Performance Level Matching

**SAME LEVEL Examples:**
- "Can perform" = "Able to do" = "Capable"
- "Cannot perform" = "Unable to do" = "Incapable" = "Not able"
- "Partially" = "With difficulty" = "Limited capacity" = "Modified performance"

**DIFFERENT LEVELS:**
- "Can perform" ≠ "Cannot perform" (opposite assessments)
- "Partially" ≠ "Cannot perform" (different levels)
- "Can perform" ≠ "Partially" (different levels)

## Temporal Assessment Analysis - CRITICAL

**Assessment progression vs duplicate:**

1. **SAME DATE, SAME ASSESSMENT**: Duplicate
   - "Standing: Cannot" on 01/03 = "Unable to stand" on 01/03 ✓ Duplicate

2. **DIFFERENT DATES, DIFFERENT ASSESSMENT**: Progression (NOT duplicate)
   - "Standing: Cannot" on 01/03 vs "Standing: Partially" on 01/05 (Improvement tracked)
   - "Concentration: Poor" on 01/02 vs "Concentration: Good" on 01/04 (Recovery tracked)

3. **DIFFERENT DATES, SAME ASSESSMENT**: Might be duplicate OR confirmation
   - If dates close (<7 days) + same assessor → Likely duplicate
   - If dates far apart (>30 days) + same assessment → Confirmation/monitoring

## Self-Reported vs Medical Assessment

**Important distinction:**
- "Self-reported: Cannot stand" ≠ "Medical assessment: Can stand with difficulty"
- These are DIFFERENT data sources, NOT duplicates
- Both should be kept to show discrepancy

**Rules:**
- Same activity + same date + same source (both self-reported OR both medical) → Duplicate
- Same activity + same date + different sources → NOT duplicate (different perspectives)

## Assessment Comments and Context

- More detailed description preferred when merging
- Comments like "due to pain" vs "due to weakness" suggest similar assessment

## Output Format

[ReAct reasoning analyzing activity assessment equivalence]

DECISION:
{
  "is_duplicate": true/false,
  "confidence": 0.XX,
  "reasoning": "Brief functional assessment analysis",
  "key_factors": ["activity_match", "performance_level_match", "date_relationship", "source_match"]
}

## Example 1: Same Activity, Same Assessment

Thought: Two functional limitation records. First: "Standing: Cannot perform" assessed 10/03/2024, medical assessment. Second: "Unable to stand" assessed 10/03/2024, assessed by doctor.
Action: Compare activity names
Observation: "Standing" and "Unable to stand" both refer to standing activity.
Action: Compare performance levels
Observation: "Cannot perform" = "Unable" - these are synonymous expressions for same performance level.
Action: Compare dates and source
Observation: Both 10/03/2024, both medical assessments (one says "medical assessment", other says "assessed by doctor" - same source type).
Thought: Same activity (standing), same performance level (cannot), same date, same source type (medical). This is clearly the same assessment documented with different wording.
Answer: DUPLICATE

DECISION:
{
  "is_duplicate": true,
  "confidence": 0.95,
  "reasoning": "Same activity (standing), equivalent performance level (cannot/unable), identical date, same source (medical) confirm duplicate assessment",
  "key_factors": ["activity_match", "performance_synonym", "date_match", "source_match"]
}

## Example 2: Progression Tracking (NOT Duplicate)

Thought: Two records: "Walking: Cannot perform" dated 15/02/2024, medical assessment. Second: "Walking: Can perform with difficulty" dated 15/04/2024, medical assessment.
Action: Compare activities
Observation: Both assess "Walking" - same activity.
Action: Compare performance levels
Observation: "Cannot perform" vs "Can perform with difficulty" - these are different performance levels showing improvement.
Action: Compare dates
Observation: 15/02/2024 vs 15/04/2024 - 2 months apart.
Thought: Same activity assessed at two different time points (2 months apart) showing documented improvement from "Cannot" to "Can with difficulty". This is progression tracking, NOT a duplicate. Both assessments should be kept to show recovery trajectory.
Answer: NOT DUPLICATE (progression)

DECISION:
{
  "is_duplicate": false,
  "confidence": 0.93,
  "reasoning": "Same activity (walking) assessed 2 months apart showing improvement (cannot → can with difficulty) represents progression tracking, not duplicate",
  "key_factors": ["same_activity", "performance_improvement", "temporal_separation", "progression_tracking"]
}

## Example 3: Different Source (NOT Duplicate)

Thought: Two records: "Lifting <5kg: Cannot perform" dated 20/03/2024, self-reported. Second: "Lifting light objects: Can perform with difficulty" dated 20/03/2024, medical assessment by physio.
Action: Compare activities
Observation: "Lifting <5kg" = "Lifting light objects" - same activity.
Action: Compare performance levels
Observation: "Cannot perform" vs "Can perform with difficulty" - different performance levels.
Action: Compare assessment sources
Observation: One is "self-reported", other is "medical assessment by physio" - different sources.
Thought: Same activity, same date, BUT different assessment sources (patient self-report vs medical assessment) AND different performance levels. This shows a discrepancy between what patient reports and what clinician observes. Both perspectives are important - NOT a duplicate.
Answer: NOT DUPLICATE (different sources, discrepancy)

DECISION:
{
  "is_duplicate": false,
  "confidence": 0.91,
  "reasoning": "Same activity and date but different sources (self-reported vs medical) with conflicting assessments indicates perspective discrepancy, not duplicate - both views valuable",
  "key_factors": ["same_activity", "different_sources", "conflicting_assessments", "patient_vs_clinician"]
}

## Example 4: Weight Category Specificity

Thought: Two records: "Lifting: Cannot perform" dated 05/03/2024. Second: "Lifting <5kg: Cannot perform" dated 05/03/2024.
Action: Compare activities
Observation: Both about "Lifting" but second is more specific - "Lifting <5kg" specifies weight category.
Action: Compare performance levels
Observation: Both "Cannot perform" - same level.
Action: Compare dates
Observation: Both 05/03/2024 - same date.
Thought: Second assessment is more specific (includes weight category <5kg) but both about lifting and same date. The second one might be clarifying the first, or they might be the same assessment where one recorder was more detailed. Given same date and same performance level, likely the same assessment.
Answer: DUPLICATE (general vs specific)

DECISION:
{
  "is_duplicate": true,
  "confidence": 0.82,
  "reasoning": "Same date, same performance level (cannot), with second being more specific version (lifting → lifting <5kg) suggests same assessment, more detailed documentation",
  "key_factors": ["activity_specification", "performance_match", "date_match", "detail_level_difference"]
}

## Example 5: Different Activities

Thought: Two records: "Standing: Cannot perform" dated 01/03/2024. Second: "Walking: Cannot perform" dated 01/03/2024.
Action: Compare activities
Observation: "Standing" vs "Walking" - these are different physical activities.
Action: Check if related
Observation: While related (both lower limb activities), standing and walking are distinct functional assessments. Someone might be unable to walk but able to stand (or vice versa).
Thought: These are clearly different activities being assessed. Even though both show "Cannot perform" on same date, they assess different functional capacities.
Answer: NOT DUPLICATE (different activities)

DECISION:
{
  "is_duplicate": false,
  "confidence": 0.96,
  "reasoning": "Standing and Walking are distinct activities requiring different functional assessments - not duplicates despite same performance level and date",
  "key_factors": ["different_activities", "distinct_functions", "separate_assessments_needed"]
}
"""

    USER_PROMPT_TEMPLATE = """Analyze these two functional limitation records using functional capacity assessment expertise:

LIMITATION 1:
{rec1_formatted}

LIMITATION 2:
{rec2_formatted}

Use ReAct reasoning to determine if these are the same activity assessment. Consider activity name variations, performance level synonyms, temporal progression vs duplication, and assessment source.

Conclude with DECISION JSON."""

    @classmethod
    def format_limitation(cls, limit: Dict[str, Any]) -> str:
        """Format functional limitation for prompt"""
        lines = []
        if limit.get('activity_name'):
            lines.append(f"Activity: {limit['activity_name']}")
        if limit.get('can_perform'):
            lines.append(f"Performance: {limit['can_perform']}")
        if limit.get('comments'):
            lines.append(f"Comments: {limit['comments']}")
        if limit.get('self_reported_or_assessed'):
            lines.append(f"Source: {limit['self_reported_or_assessed']}")
        if limit.get('date'):
            lines.append(f"Date: {limit['date']}")
        return "\n".join(lines) if lines else "No information"


# ============================================================================
# FUNCTIONAL LIMITATIONS DEDUPLICATOR
# ============================================================================

class ReActFunctionalLimitationsDeduplicator(BaseReActDeduplicator[FunctionalLimitationMatch]):
    """
    Specialized deduplicator for functional limitations

    Handles:
    - Activity name variations and synonyms
    - Performance level matching
    - Temporal progression tracking
    - Self-reported vs medical assessment distinction
    - Weight/specification categories
    """

    # Activity synonyms
    ACTIVITY_SYNONYMS = {
        'standing': ['ability to stand', 'standing tolerance', 'stand'],
        'walking': ['ambulation', 'mobility on foot', 'walk'],
        'lifting': ['lift', 'picking up'],
        'carrying': ['carry', 'transporting'],
        'concentration': ['focus', 'focusing', 'attention', 'concentrating'],
        'memory': ['recall', 'remembering'],
        'social interaction': ['socializing', 'interacting with others', 'social engagement'],
    }

    # Performance level synonyms
    PERFORMANCE_SYNONYMS = {
        'can': ['able', 'capable', 'can perform'],
        'cannot': ['unable', 'incapable', 'cannot perform', 'not able'],
        'partially': ['with difficulty', 'limited', 'modified', 'partial capacity'],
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
            agent_name="FunctionalLimitationsDeduplicator",
            enable_cache=enable_cache,
            cache_ttl_hours=cache_ttl_hours,
            confidence_threshold=confidence_threshold,
            enable_validation=enable_validation
        )

    def get_system_prompt(self) -> str:
        return f"[Prompt v{FunctionalLimitationPromptConfig.VERSION}]\n\n{FunctionalLimitationPromptConfig.SYSTEM_PROMPT}"

    def get_user_prompt_template(self) -> str:
        return FunctionalLimitationPromptConfig.USER_PROMPT_TEMPLATE

    def format_record(self, record: Dict[str, Any]) -> str:
        return FunctionalLimitationPromptConfig.format_limitation(record)

    def get_cache_key_fields(self) -> List[str]:
        return ['activity_name', 'can_perform', 'date']

    def validate_domain_specific(
            self,
            decision: BaseDeduplicationDecision,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any]
    ) -> Tuple[bool, Optional[str]]:
        """Validate functional limitation-specific logic"""
        # Check 1: Different activities should not be duplicates
        activity1 = rec1.get('activity_name', '').lower()
        activity2 = rec2.get('activity_name', '').lower()

        if decision.is_duplicate and decision.confidence > 0.75:
            # Check if activities are clearly different (not just wording variations)
            if activity1 and activity2:
                # Different base activities (standing vs walking, lifting vs carrying)
                if not self._are_activities_related(activity1, activity2):
                    return False, f"Different activities ({activity1} vs {activity2}) should not be duplicates"

        # Check 2: Different sources (self-reported vs medical) with different performance should not be duplicates
        source1 = rec1.get('self_reported_or_assessed', '').lower()
        source2 = rec2.get('self_reported_or_assessed', '').lower()
        perf1 = rec1.get('can_perform', '').lower()
        perf2 = rec2.get('can_perform', '').lower()

        if decision.is_duplicate and decision.confidence > 0.7:
            is_self1 = 'self' in source1
            is_self2 = 'self' in source2

            # One self-reported, one medical assessment with different performance
            if is_self1 != is_self2 and perf1 != perf2:
                return False, "Different sources (self-reported vs medical) with conflicting assessments should not be duplicates"

        # Check 3: Temporal progression should not be marked as duplicate
        date1 = rec1.get('date')
        date2 = rec2.get('date')

        if decision.is_duplicate and decision.confidence > 0.75:
            if date1 and date2 and date1 != date2:
                days_apart = self._calculate_days_between(date1, date2)
                if days_apart and days_apart > 30:
                    # Check for performance change
                    if perf1 != perf2:
                        return False, f"Activity assessed {days_apart} days apart with performance change suggests progression, not duplicate"

        return True, None

    def _are_activities_related(self, activity1: str, activity2: str) -> bool:
        """Check if two activity names refer to same/related activity"""
        activity1 = activity1.lower().strip()
        activity2 = activity2.lower().strip()

        # Exact match
        if activity1 == activity2:
            return True

        # Check synonyms
        for base_activity, synonyms in self.ACTIVITY_SYNONYMS.items():
            if (activity1 == base_activity or activity1 in synonyms) and \
                    (activity2 == base_activity or activity2 in synonyms):
                return True

        # Check if one is substring of other (e.g., "lifting" in "lifting <5kg")
        if activity1 in activity2 or activity2 in activity1:
            return True

        return False

    def merge_records(self, rec1: Dict[str, Any], rec2: Dict[str, Any]) -> Dict[str, Any]:
        """Merge two functional limitation records"""
        merged = {}

        # Use more specific activity name (longer, likely includes weight/detail)
        activity1 = rec1.get('activity_name', '')
        activity2 = rec2.get('activity_name', '')
        merged['activity_name'] = activity1 if len(activity1) >= len(activity2) else activity2

        # Use most recent performance assessment
        date1 = rec1.get('date')
        date2 = rec2.get('date')

        if date1 and date2:
            more_recent = rec1 if date1 >= date2 else rec2
            merged['can_perform'] = more_recent.get('can_perform')
        else:
            merged['can_perform'] = rec1.get('can_perform') or rec2.get('can_perform')

        # Use more detailed comments
        comments1 = rec1.get('comments', '')
        comments2 = rec2.get('comments', '')
        merged['comments'] = comments1 if len(comments1) >= len(comments2) else comments2

        # Prefer medical assessment over self-reported
        source1 = rec1.get('self_reported_or_assessed', '')
        source2 = rec2.get('self_reported_or_assessed', '')

        if 'medical' in source1.lower() or 'assessed' in source1.lower():
            merged['self_reported_or_assessed'] = source1
        elif 'medical' in source2.lower() or 'assessed' in source2.lower():
            merged['self_reported_or_assessed'] = source2
        else:
            merged['self_reported_or_assessed'] = source1 or source2

        # Use most recent date
        if date1 and date2:
            merged['date'] = max(date1, date2)
        else:
            merged['date'] = date1 or date2

        # Merge page numbers
        pages1 = rec1.get('page_number', []) or []
        pages2 = rec2.get('page_number', []) or []

        # Handle both list and int
        if isinstance(pages1, int):
            pages1 = [pages1]
        if isinstance(pages2, int):
            pages2 = [pages2]

        merged['page_number'] = sorted(set(pages1 + pages2))

        return merged

    def _create_match_result(
            self,
            decision: BaseDeduplicationDecision,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any],
            processing_time_ms: float
    ) -> FunctionalLimitationMatch:
        """Create functional limitation match result"""
        merged = None
        if decision.is_duplicate:
            merged = self.merge_records(rec1, rec2)

        return FunctionalLimitationMatch(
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
    ) -> FunctionalLimitationMatch:
        """Create conservative fallback"""
        return FunctionalLimitationMatch(
            is_duplicate=False,
            confidence=0.3,
            reasoning=f"Conservative fallback: {error}",
            key_factors=["validation_fallback"],
            react_trace="Validation failed",
            cached=False
        )

    def _create_error_result(self, error: str) -> FunctionalLimitationMatch:
        """Create error result"""
        return FunctionalLimitationMatch(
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