# src/infrastructure/llm/deduplication/react_rtw_dedup.py
"""
Return to Work Deduplicator - Handles certified periods, work capacity assessments
Challenges: Overlapping certifications, capacity descriptions, prognosis updates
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

class RTWMatch(BaseMatchResult):
    """Result of RTW comparison"""
    pass


# ============================================================================
# PROMPT CONFIGURATION
# ============================================================================

class RTWPromptConfig:
    """Prompts for RTW deduplication"""

    VERSION = "1.0_RTW_REACT"

    SYSTEM_PROMPT = """You are a return-to-work assessment expert specializing in identifying duplicate RTW entries.

Your task is to determine if two return-to-work records refer to the same RTW assessment or certification using ReAct reasoning.

## ReAct Process

Follow this pattern:

**Thought**: What RTW information is described?
**Action**: Compare certified periods and work capacity
**Observation**: What do I find?
**Thought**: Are these the same RTW assessment?
**Action**: Check dates, doctors, and capacity descriptions
**Observation**: What patterns emerge?
**Thought**: Consider updates vs duplicates
**Answer**: Decision with confidence

## RTW Component Types

**1. CERTIFIED PERIODS OFF WORK:**
- Start date and end date
- Certifying doctor
- Certificate type (fully unfit, partially fit, fit with modifications)

**2. SUITABLE DUTIES CAPACITY:**
- Can/cannot perform suitable duties
- Specific duties that can be performed
- Required modifications/accommodations
- Duration limitations (hours per day/week)

**3. RTW PROGNOSIS:**
- Expected timeframe for return
- Likelihood (good/fair/poor/guarded)
- Barriers and facilitators

**4. FUTURE CAPACITY:**
- Long-term assessment
- Permanent vs temporary restrictions
- Improvement potential

## Certified Period Matching - CRITICAL

**SAME PERIOD Examples:**
- "Unfit 01/03-15/03" = "Cannot work 01/03-15/03" = "Off work 01/03 to 15/03"
- "Partially fit 10/02-28/02 4hrs/day" = "Can work modified duties 4 hours daily 10/02-28/02"

**DIFFERENT PERIODS:**
- "Unfit 01/03-15/03" ≠ "Unfit 16/03-31/03" (sequential, not duplicate)
- "Unfit 01/03-15/03" ≠ "Partially fit 01/03-15/03" (conflicting assessments, NOT duplicate)

**Rules:**
- Exact date overlap + same capacity → Duplicate
- Sequential periods (no gap) → NOT duplicate (continuation)
- Same dates but conflicting capacity (unfit vs fit) → NOT duplicate (conflicting assessments)
- Overlapping periods + same doctor → Likely duplicate

## Capacity Description Matching

**SAME CAPACITY Examples:**
- "Cannot perform suitable duties" = "Unfit for any work" = "Unable to work"
- "Fit for light duties 4 hours/day" = "Can perform modified work half-time" = "4hr/day light duties"
- "No lifting >5kg" = "Cannot lift more than 5 kilograms" = "Lifting restricted to <5kg"

**DIFFERENT CAPACITIES:**
- "Fully unfit" ≠ "Fit with modifications" (different capacity levels)
- "4 hours/day" ≠ "8 hours/day" (different duration)
- "Light duties only" ≠ "Full duties" (different capacity)

## Prognosis Updates vs Duplicates

**PROGRESSION (NOT Duplicate):**
- "Poor prognosis" on 01/02 → "Fair prognosis" on 01/04 (improvement documented)
- "Expected RTW 6 weeks" on 01/02 → "Expected RTW 2 weeks" on 01/04 (updated timeline)
- "Barriers: pain, mobility" → "Barriers: pain only" (barriers reduced)

**DUPLICATE:**
- "Good prognosis" on 01/03 by Dr. Smith = "Favorable outlook for RTW" on 01/03 by Dr. Smith
- Same barrier list, same date, different wording

## Certifying Doctor Matching

- Same surname → Likely same doctor
- "Dr. Smith" = "Smith" = "Dr. J. Smith"
- Different doctors + same dates + same certification → Possible duplicate (administrative error)

## Output Format

[ReAct reasoning analyzing RTW equivalence]

DECISION:
{
  "is_duplicate": true/false,
  "confidence": 0.XX,
  "reasoning": "Brief RTW analysis",
  "key_factors": ["period_overlap", "capacity_match", "doctor_match", "temporal_relationship"]
}

## Example 1: Same Certified Period

Thought: Two RTW records. First: "Certified unfit for work 05/03/2024 to 19/03/2024" by Dr. Johnson. Second: "Cannot work, certified off 05/03/2024 - 19/03/2024" by Johnson.
Action: Compare certified period dates
Observation: Both have exact same dates - 05/03/2024 to 19/03/2024.
Action: Compare capacity assessment
Observation: "Unfit for work" = "Cannot work" - these are synonymous terms for same capacity (fully unfit).
Action: Compare certifying doctors
Observation: "Dr. Johnson" vs "Johnson" - same doctor, just missing title in second entry.
Thought: Identical date range, same capacity level (fully unfit), same certifying doctor. This is clearly the same certification recorded twice with slightly different wording.
Answer: DUPLICATE

DECISION:
{
  "is_duplicate": true,
  "confidence": 0.96,
  "reasoning": "Identical certified period (05/03-19/03), same capacity (unfit/cannot work), same doctor (Johnson) confirm duplicate certification",
  "key_factors": ["exact_date_match", "capacity_synonym", "doctor_match"]
}

## Example 2: Sequential Certifications (NOT Duplicate)

Thought: Two records: "Unfit for work 01/03/2024 to 15/03/2024" by Dr. Smith. Second: "Unfit for work 16/03/2024 to 31/03/2024" by Dr. Smith.
Action: Compare dates
Observation: First period ends 15/03/2024, second starts 16/03/2024 - sequential with no gap.
Action: Compare capacity
Observation: Both "Unfit for work" - same capacity level.
Action: Check if overlapping or sequential
Observation: No overlap - these are back-to-back certifications.
Thought: These are sequential certifications by same doctor for the same capacity. This is NOT a duplicate - this is the doctor extending the period of unfitness with a new certificate. Common practice when worker remains unfit beyond initial certificate period.
Answer: NOT DUPLICATE (sequential extension)

DECISION:
{
  "is_duplicate": false,
  "confidence": 0.90,
  "reasoning": "Sequential certified periods (15/03 → 16/03) with same capacity by same doctor represents certificate extension, not duplicate",
  "key_factors": ["sequential_dates", "no_overlap", "certificate_extension"]
}

## Example 3: Same Capacity, Different Wording

Thought: Two records: "Fit for light duties 4 hours per day" assessed 10/02/2024. Second: "Can perform modified work half-time" assessed 10/02/2024.
Action: Compare dates
Observation: Both assessed 10/02/2024 - same date.
Action: Compare capacity descriptions
Observation: "4 hours per day" = "half-time" (assuming 8-hour workday). "Light duties" = "modified work". These describe the same capacity.
Action: Check for other differences
Observation: Same date, same capacity level, just different terminology.
Thought: These are the same work capacity assessment - 4 hours/day of light/modified duties - documented with different wording on the same date.
Answer: DUPLICATE

DECISION:
{
  "is_duplicate": true,
  "confidence": 0.88,
  "reasoning": "Same assessment date (10/02) with equivalent capacity descriptions (4hrs/day = half-time, light duties = modified work) indicates duplicate",
  "key_factors": ["date_match", "capacity_equivalent", "terminology_variation"]
}

## Example 4: Prognosis Update (NOT Duplicate)

Thought: Two records: "RTW prognosis: Poor, expected 12 weeks" dated 01/02/2024. Second: "RTW prognosis: Fair, expected 4 weeks" dated 01/05/2024.
Action: Compare dates
Observation: 01/02/2024 vs 01/05/2024 - 3 months apart.
Action: Compare prognosis assessments
Observation: "Poor" changed to "Fair" - improvement. "12 weeks" changed to "4 weeks" - reduced expected time.
Thought: This shows documented progression/improvement in prognosis over 3 months. This is NOT a duplicate - it's tracking of how the return-to-work outlook has improved over time. Both assessments should be kept to show the trajectory.
Answer: NOT DUPLICATE (prognosis progression)

DECISION:
{
  "is_duplicate": false,
  "confidence": 0.92,
  "reasoning": "Prognosis assessed 3 months apart showing improvement (Poor → Fair, 12wks → 4wks) represents progression tracking, not duplicate",
  "key_factors": ["temporal_separation", "prognosis_improvement", "timeline_update", "progression_tracking"]
}

## Example 5: Conflicting Assessments (NOT Duplicate)

Thought: Two records: "Fully unfit for work" certified 15/03/2024 by Dr. A. Second: "Fit for modified duties 6 hours/day" assessed 15/03/2024 by Dr. B.
Action: Compare dates
Observation: Both 15/03/2024 - same date.
Action: Compare capacity assessments
Observation: "Fully unfit" vs "Fit for modified duties" - these are completely contradictory assessments.
Action: Compare doctors
Observation: Different doctors - Dr. A vs Dr. B.
Thought: Same date but conflicting assessments from different doctors. This is NOT a duplicate - these are genuinely different medical opinions that need to be reconciled. Could be treating doctor vs independent medical examiner, or second opinion situation.
Answer: NOT DUPLICATE (conflicting assessments)

DECISION:
{
  "is_duplicate": false,
  "confidence": 0.94,
  "reasoning": "Same date but contradictory capacity assessments (fully unfit vs fit for modified duties) from different doctors indicates conflicting medical opinions, not duplicate",
  "key_factors": ["conflicting_assessments", "different_doctors", "medical_opinion_difference"]
}
"""

    USER_PROMPT_TEMPLATE = """Analyze these two return-to-work records using RTW assessment expertise:

RTW RECORD 1:
{rec1_formatted}

RTW RECORD 2:
{rec2_formatted}

Use ReAct reasoning to determine if these are the same RTW assessment. Consider certified period overlaps, capacity descriptions, sequential vs duplicate, and prognosis updates.

Conclude with DECISION JSON."""

    @classmethod
    def format_rtw(cls, rtw: Dict[str, Any]) -> str:
        """Format RTW record for prompt"""
        lines = []

        # Certified periods
        if rtw.get('certified_periods'):
            lines.append("Certified Periods:")
            for period in rtw['certified_periods']:
                start = period.get('start_date', 'N/A')
                end = period.get('end_date', 'N/A')
                doctor = period.get('certifying_doctor', 'N/A')
                cert_type = period.get('certificate_type', 'N/A')
                lines.append(f"  {start} to {end} ({cert_type}) by {doctor}")

        # Suitable duties
        if rtw.get('suitable_duties'):
            duties = rtw['suitable_duties']
            lines.append("Suitable Duties:")
            if duties.get('can_perform'):
                lines.append(f"  Can Perform: {duties['can_perform']}")
            if duties.get('duties_description'):
                lines.append(f"  Description: {duties['duties_description']}")
            if duties.get('duration_limitations'):
                lines.append(f"  Duration: {duties['duration_limitations']}")

        # RTW Prognosis
        if rtw.get('rtw_prognosis'):
            prog = rtw['rtw_prognosis']
            lines.append("RTW Prognosis:")
            if prog.get('likelihood'):
                lines.append(f"  Likelihood: {prog['likelihood']}")
            if prog.get('expected_timeframe'):
                lines.append(f"  Timeframe: {prog['expected_timeframe']}")
            if prog.get('barriers'):
                lines.append(f"  Barriers: {', '.join(prog['barriers'])}")

        # Future capacity
        if rtw.get('future_capacity'):
            cap = rtw['future_capacity']
            lines.append("Future Capacity:")
            if cap.get('permanent_vs_temporary'):
                lines.append(f"  Type: {cap['permanent_vs_temporary']}")
            if cap.get('permanent_restrictions'):
                lines.append(f"  Restrictions: {', '.join(cap['permanent_restrictions'])}")

        return "\n".join(lines) if lines else "No RTW information"


# ============================================================================
# RTW DEDUPLICATOR
# ============================================================================

class ReActRTWDeduplicator(BaseReActDeduplicator[RTWMatch]):
    """
    Specialized deduplicator for return-to-work assessments

    Handles:
    - Certified period overlap detection
    - Work capacity description matching
    - Sequential vs duplicate certifications
    - Prognosis progression tracking
    - Doctor name matching
    """

    # Common capacity synonyms
    CAPACITY_SYNONYMS = {
        'unfit': ['cannot work', 'unable to work', 'off work', 'fully unfit'],
        'light duties': ['modified duties', 'restricted duties', 'suitable duties'],
        'part-time': ['reduced hours', 'partial capacity', 'half-time'],
        'full duties': ['normal duties', 'pre-injury duties', 'unrestricted'],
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
            agent_name="RTWDeduplicator",
            enable_cache=enable_cache,
            cache_ttl_hours=cache_ttl_hours,
            confidence_threshold=confidence_threshold,
            enable_validation=enable_validation
        )

    def get_system_prompt(self) -> str:
        return f"[Prompt v{RTWPromptConfig.VERSION}]\n\n{RTWPromptConfig.SYSTEM_PROMPT}"

    def get_user_prompt_template(self) -> str:
        return RTWPromptConfig.USER_PROMPT_TEMPLATE

    def format_record(self, record: Dict[str, Any]) -> str:
        return RTWPromptConfig.format_rtw(record)

    def get_cache_key_fields(self) -> List[str]:
        # Use first certified period if available
        return ['suitable_duties', 'rtw_prognosis']

    def validate_domain_specific(
            self,
            decision: BaseDeduplicationDecision,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any]
    ) -> Tuple[bool, Optional[str]]:
        """Validate RTW-specific logic"""
        # Check 1: Conflicting capacity assessments should not be duplicates
        if decision.is_duplicate and decision.confidence > 0.7:
            capacity1 = self._extract_capacity_level(rec1)
            capacity2 = self._extract_capacity_level(rec2)

            if capacity1 and capacity2:
                # Check if conflicting (unfit vs fit)
                if ('unfit' in capacity1 and 'fit' in capacity2 and 'unfit' not in capacity2) or \
                        ('unfit' in capacity2 and 'fit' in capacity1 and 'unfit' not in capacity1):
                    return False, "Conflicting capacity assessments (unfit vs fit) should not be duplicates"

        # Check 2: Sequential periods should not be marked as duplicates
        periods1 = rec1.get('certified_periods', [])
        periods2 = rec2.get('certified_periods', [])

        if decision.is_duplicate and decision.confidence > 0.75:
            if periods1 and periods2:
                # Check if periods are sequential (not overlapping)
                for p1 in periods1:
                    for p2 in periods2:
                        if self._are_sequential(p1, p2):
                            return False, "Sequential certified periods should not be duplicates"

        return True, None

    def _extract_capacity_level(self, record: Dict[str, Any]) -> Optional[str]:
        """Extract capacity level from RTW record"""
        # Check certified periods
        periods = record.get('certified_periods', [])
        if periods:
            cert_type = periods[0].get('certificate_type', '').lower()
            if cert_type:
                return cert_type

        # Check suitable duties
        duties = record.get('suitable_duties', {})
        if duties:
            can_perform = str(duties.get('can_perform', '')).lower()
            if can_perform:
                return can_perform

        return None

    def _are_sequential(self, period1: Dict[str, Any], period2: Dict[str, Any]) -> bool:
        """Check if two periods are sequential (not overlapping)"""
        try:
            from datetime import datetime, timedelta

            end1 = period1.get('end_date')
            start2 = period2.get('start_date')

            if not end1 or not start2:
                return False

            # Handle "ongoing"
            if 'ongoing' in str(end1).lower():
                return False

            d_end1 = datetime.strptime(end1, '%d/%m/%Y')
            d_start2 = datetime.strptime(start2, '%d/%m/%Y')

            # Sequential if start2 is within 1 day of end1
            return 0 <= (d_start2 - d_end1).days <= 1
        except:
            return False

    def merge_records(self, rec1: Dict[str, Any], rec2: Dict[str, Any]) -> Dict[str, Any]:
        """Merge two RTW records"""
        merged = {}

        # Merge certified periods (remove exact duplicates)
        periods1 = rec1.get('certified_periods', []) or []
        periods2 = rec2.get('certified_periods', []) or []

        all_periods = periods1 + periods2
        unique_periods = []
        seen = set()

        for period in all_periods:
            key = (period.get('start_date'), period.get('end_date'), period.get('certifying_doctor'))
            if key not in seen:
                seen.add(key)
                unique_periods.append(period)

        merged['certified_periods'] = sorted(unique_periods, key=lambda x: x.get('start_date', '9999-99-99'))

        # Merge suitable duties (use most recent or most detailed)
        duties1 = rec1.get('suitable_duties', {})
        duties2 = rec2.get('suitable_duties', {})

        if duties1 and duties2:
            # Use most detailed description
            desc1 = duties1.get('duties_description', '')
            desc2 = duties2.get('duties_description', '')
            merged['suitable_duties'] = duties1 if len(desc1) >= len(desc2) else duties2
        else:
            merged['suitable_duties'] = duties1 or duties2 or {}

        # Merge RTW prognosis (use most recent)
        prog1 = rec1.get('rtw_prognosis', {})
        prog2 = rec2.get('rtw_prognosis', {})
        merged['rtw_prognosis'] = prog2 if prog2 else prog1

        # Merge future capacity
        cap1 = rec1.get('future_capacity', {})
        cap2 = rec2.get('future_capacity', {})
        merged['future_capacity'] = cap2 if cap2 else cap1

        # Merge graduated RTW plan
        plan1 = rec1.get('graduated_rtw_plan', {})
        plan2 = rec2.get('graduated_rtw_plan', {})
        merged['graduated_rtw_plan'] = plan2 if plan2 else plan1

        return merged

    def _create_match_result(
            self,
            decision: BaseDeduplicationDecision,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any],
            processing_time_ms: float
    ) -> RTWMatch:
        """Create RTW match result"""
        merged = None
        if decision.is_duplicate:
            merged = self.merge_records(rec1, rec2)

        return RTWMatch(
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
    ) -> RTWMatch:
        """Create conservative fallback"""
        return RTWMatch(
            is_duplicate=False,
            confidence=0.3,
            reasoning=f"Conservative fallback: {error}",
            key_factors=["validation_fallback"],
            react_trace="Validation failed",
            cached=False
        )

    def _create_error_result(self, error: str) -> RTWMatch:
        """Create error result"""
        return RTWMatch(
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