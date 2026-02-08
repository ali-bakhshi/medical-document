# src/infrastructure/llm/deduplication/react_treatment_dedup.py
"""
Treatment Deduplicator - Handles treatment name variations, ongoing vs completed
Challenges: Same treatment different terminology, overlapping treatment periods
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

class TreatmentMatch(BaseMatchResult):
    """Result of treatment comparison"""
    pass


# ============================================================================
# PROMPT CONFIGURATION
# ============================================================================

class TreatmentPromptConfig:
    """Prompts for treatment deduplication"""

    VERSION = "1.0_TREATMENT_REACT"

    SYSTEM_PROMPT = """You are a medical treatment expert specializing in identifying duplicate treatment entries.

Your task is to determine if two treatment records refer to the same treatment episode using ReAct reasoning.

## ReAct Process

Follow this pattern:

**Thought**: What treatments are described?
**Action**: Compare treatment types and names
**Observation**: What do I find?
**Thought**: Are these the same treatment?
**Action**: Check dates and practitioners
**Observation**: What patterns emerge?
**Thought**: Consider treatment duration and response
**Answer**: Decision with confidence

## Treatment Type Matching

**SAME TREATMENT Examples:**
- "Physiotherapy" = "Physical therapy" = "Physio"
- "Cognitive Behavioral Therapy" = "CBT" = "Cognitive therapy"
- "Manual therapy" = "Manipulative therapy"
- "Hydrotherapy" = "Aquatic therapy" = "Water therapy"
- "TENS" = "Transcutaneous Electrical Nerve Stimulation"
- "Spinal manipulation" = "Chiropractic adjustment"

**DIFFERENT TREATMENTS:**
- "Physiotherapy" ≠ "Hydrotherapy" (different modalities, though related)
- "Surgery" ≠ "Conservative management"
- "Acupuncture" ≠ "Dry needling" (different techniques)

## Date Overlap Analysis - CRITICAL

**Treatment period overlaps:**
1. **SAME DATES or OVERLAPPING**: Likely same treatment, just recorded differently
2. **SEQUENTIAL** (end → start): Might be continuation or new course
3. **COMPLETELY SEPARATE**: Different treatment episodes

**Rules:**
- Same start date → Likely duplicate
- Overlapping periods + same treatment type → Duplicate
- Sequential periods (gap <14 days) + same treatment → Might be continuation (NOT duplicate)
- Large gap (>90 days) + same treatment → Different episodes (NOT duplicate)

## Treatment Status Considerations

- "Ongoing" vs "Completed" with overlapping dates → Might be same treatment, status update
- "Planned" vs "Commenced" → Progression, NOT duplicate
- Multiple "ongoing" same treatment → Likely duplicate

## Practitioner Matching

- Same practitioner + same treatment + overlapping dates → High confidence duplicate
- Different practitioners + same treatment type → Might be different opinions/approaches

## Treatment Response

- Same treatment with documented response over time → Likely same course
- "No improvement" → "Significant improvement" with same treatment → Likely same course, updated response

## Output Format

[ReAct reasoning analyzing treatment equivalence]

DECISION:
{
  "is_duplicate": true/false,
  "confidence": 0.XX,
  "reasoning": "Brief treatment analysis",
  "key_factors": ["treatment_type_match", "date_overlap", "practitioner_match", "response_consistency"]
}

## Example 1: Same Treatment, Overlapping Dates

Thought: Two treatment records. First: "Physiotherapy" started 01/03/2024, end date "ongoing", by Dr. Smith. Second: "Physical therapy" started 01/03/2024, end date 30/04/2024, by Sarah Smith.
Action: Compare treatment types
Observation: "Physiotherapy" and "Physical therapy" are the same treatment - synonymous terms.
Action: Compare start dates
Observation: Both started 01/03/2024 - identical start date.
Action: Compare practitioners
Observation: Dr. Smith vs Sarah Smith - likely same person (Dr. Sarah Smith), just documented differently.
Thought: Same treatment type, identical start date, same practitioner. One says "ongoing", other has end date - this is the same treatment, just recorded at different times or with different information completeness.
Answer: DUPLICATE

DECISION:
{
  "is_duplicate": true,
  "confidence": 0.92,
  "reasoning": "Same treatment (physiotherapy/physical therapy synonym), identical start date (01/03/2024), and same practitioner (Dr. Smith/Sarah Smith) indicate duplicate entry with status variation",
  "key_factors": ["treatment_synonym", "start_date_match", "practitioner_match", "status_variation"]
}

## Example 2: Sequential Treatment (NOT Duplicate)

Thought: Two records: "Physiotherapy" 10/01/2024 to 28/02/2024, response "Some improvement". Second: "Physiotherapy" 15/03/2024 to ongoing, response "Significant improvement".
Action: Compare treatment types
Observation: Both "Physiotherapy" - same treatment type.
Action: Compare dates
Observation: First ended 28/02/2024, second started 15/03/2024. Gap of 15 days.
Action: Compare responses
Observation: Different responses - "Some improvement" vs "Significant improvement". Shows progression.
Thought: Same treatment type, but there's a 15-day gap between courses and documented progression in response. This looks like a second course of physiotherapy after break, NOT a duplicate.
Answer: NOT DUPLICATE

DECISION:
{
  "is_duplicate": false,
  "confidence": 0.85,
  "reasoning": "Same treatment type (Physiotherapy) but sequential courses with 15-day gap and progressive improvement (Some → Significant) indicates second treatment episode, not duplicate",
  "key_factors": ["sequential_dates", "treatment_gap", "response_progression", "separate_episodes"]
}

## Example 3: Same Treatment, Different Practitioner (Duplicate)

Thought: Two records: "Manual therapy for lower back" by Dr. Johnson, started 05/02/2024. Second: "Manipulative therapy lumbar spine" by Johnson, started 05/02/2024.
Action: Compare treatment types
Observation: "Manual therapy" and "Manipulative therapy" are synonymous in musculoskeletal treatment. "Lower back" = "Lumbar spine" (same anatomical region).
Action: Compare dates
Observation: Both started 05/02/2024 - identical.
Action: Compare practitioners
Observation: "Dr. Johnson" vs "Johnson" - same person, just missing title in second entry.
Thought: Same treatment (synonymous terms), same anatomical target, same start date, same practitioner. This is clearly a duplicate with slight terminology variations.
Answer: DUPLICATE

DECISION:
{
  "is_duplicate": true,
  "confidence": 0.94,
  "reasoning": "Treatment synonyms (manual/manipulative therapy), same target (lower back/lumbar), identical start date, and same practitioner (Dr. Johnson/Johnson) confirm duplicate",
  "key_factors": ["treatment_synonym", "anatomical_match", "date_match", "practitioner_match"]
}
"""

    USER_PROMPT_TEMPLATE = """Analyze these two treatment records using medical treatment expertise:

TREATMENT 1:
{rec1_formatted}

TREATMENT 2:
{rec2_formatted}

Use ReAct reasoning to determine if these are the same treatment episode. Consider treatment name variations, date overlaps vs gaps, and practitioner information.

Conclude with DECISION JSON."""

    @classmethod
    def format_treatment(cls, treatment: Dict[str, Any]) -> str:
        """Format treatment for prompt"""
        lines = []
        if treatment.get('treatment_type'):
            lines.append(f"Treatment: {treatment['treatment_type']}")
        if treatment.get('start_date'):
            lines.append(f"Start Date: {treatment['start_date']}")
        if treatment.get('end_date'):
            lines.append(f"End Date: {treatment['end_date']}")
        if treatment.get('treating_practitioner'):
            lines.append(f"Practitioner: {treatment['treating_practitioner']}")
        if treatment.get('response'):
            lines.append(f"Response: {treatment['response']}")
        if treatment.get('future_plan'):
            lines.append(f"Future Plan: {treatment['future_plan']}")
        return "\n".join(lines) if lines else "No information"


# ============================================================================
# TREATMENT DEDUPLICATOR
# ============================================================================

class ReActTreatmentDeduplicator(BaseReActDeduplicator[TreatmentMatch]):
    """
    Specialized deduplicator for treatment records

    Handles:
    - Treatment name variations and synonyms
    - Date overlap analysis
    - Sequential vs duplicate treatments
    - Practitioner matching
    """

    # Common treatment synonyms
    TREATMENT_SYNONYMS = {
        'physiotherapy': ['physical therapy', 'physio', 'pt'],
        'cbt': ['cognitive behavioral therapy', 'cognitive therapy'],
        'hydrotherapy': ['aquatic therapy', 'water therapy'],
        'manual therapy': ['manipulative therapy', 'manipulation'],
        'tens': ['transcutaneous electrical nerve stimulation'],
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
            agent_name="TreatmentDeduplicator",
            enable_cache=enable_cache,
            cache_ttl_hours=cache_ttl_hours,
            confidence_threshold=confidence_threshold,
            enable_validation=enable_validation
        )

    def get_system_prompt(self) -> str:
        return f"[Prompt v{TreatmentPromptConfig.VERSION}]\n\n{TreatmentPromptConfig.SYSTEM_PROMPT}"

    def get_user_prompt_template(self) -> str:
        return TreatmentPromptConfig.USER_PROMPT_TEMPLATE

    def format_record(self, record: Dict[str, Any]) -> str:
        return TreatmentPromptConfig.format_treatment(record)

    def get_cache_key_fields(self) -> List[str]:
        return ['treatment_type', 'start_date', 'treating_practitioner']

    def validate_domain_specific(
            self,
            decision: BaseDeduplicationDecision,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any]
    ) -> Tuple[bool, Optional[str]]:
        """Validate treatment-specific logic"""
        # Check 1: Large date gap should not be high confidence duplicate
        start1 = rec1.get('start_date')
        start2 = rec2.get('start_date')

        if decision.is_duplicate and decision.confidence > 0.8:
            if start1 and start2:
                days_apart = self._calculate_days_between(start1, start2)
                if days_apart and days_apart > 90:
                    return False, f"High confidence duplicate with {days_apart} days between start dates suggests separate treatment episodes"

        # Check 2: Very different practitioners might indicate different treatments
        prac1 = rec1.get('treating_practitioner', '').lower()
        prac2 = rec2.get('treating_practitioner', '').lower()

        if decision.is_duplicate and decision.confidence > 0.75:
            if prac1 and prac2:
                # Extract surnames
                surname1 = prac1.split()[-1] if prac1.split() else ''
                surname2 = prac2.split()[-1] if prac2.split() else ''

                if surname1 and surname2 and surname1 != surname2:
                    # Different surnames - might be different treatments
                    return False, f"High confidence with different practitioners ({prac1} vs {prac2}) is suspicious"

        return True, None

    def merge_records(self, rec1: Dict[str, Any], rec2: Dict[str, Any]) -> Dict[str, Any]:
        """Merge two treatment records"""
        merged = {}

        # Use more specific treatment type (longer description)
        type1 = rec1.get('treatment_type', '')
        type2 = rec2.get('treatment_type', '')
        merged['treatment_type'] = type1 if len(type1) >= len(type2) else type2

        # Use earliest start date
        start_dates = [d for d in [rec1.get('start_date'), rec2.get('start_date')] if d]
        merged['start_date'] = min(start_dates) if start_dates else None

        # Use latest end date (or "ongoing" if present)
        end1 = rec1.get('end_date', '')
        end2 = rec2.get('end_date', '')

        if 'ongoing' in str(end1).lower() or 'ongoing' in str(end2).lower():
            merged['end_date'] = 'ongoing'
        else:
            end_dates = [d for d in [end1, end2] if d and d != 'ongoing']
            merged['end_date'] = max(end_dates) if end_dates else None

        # Use most recent response
        resp1_date = rec1.get('end_date') or rec1.get('start_date')
        resp2_date = rec2.get('end_date') or rec2.get('start_date')

        if resp1_date and resp2_date:
            merged['response'] = rec1.get('response') if resp1_date >= resp2_date else rec2.get('response')
        else:
            merged['response'] = rec1.get('response') or rec2.get('response')

        # Use more complete practitioner name
        prac1 = rec1.get('treating_practitioner', '')
        prac2 = rec2.get('treating_practitioner', '')
        merged['treating_practitioner'] = prac1 if len(prac1) >= len(prac2) else prac2

        # Use most recent future plan
        merged['future_plan'] = rec2.get('future_plan') or rec1.get('future_plan')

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
    ) -> TreatmentMatch:
        """Create treatment match result"""
        merged = None
        if decision.is_duplicate:
            merged = self.merge_records(rec1, rec2)

        return TreatmentMatch(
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
    ) -> TreatmentMatch:
        """Create conservative fallback"""
        return TreatmentMatch(
            is_duplicate=False,
            confidence=0.3,
            reasoning=f"Conservative fallback: {error}",
            key_factors=["validation_fallback"],
            react_trace="Validation failed",
            cached=False
        )

    def _create_error_result(self, error: str) -> TreatmentMatch:
        """Create error result"""
        return TreatmentMatch(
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