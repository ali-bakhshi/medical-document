# src/infrastructure/llm/deduplication/react_medication_dedup.py
"""
Medication Deduplicator - Handles brand names, generic names, dosage variations
Challenges: Brand vs generic, abbreviations, dosage changes over time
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

class MedicationMatch(BaseMatchResult):
    """Result of medication comparison"""
    pass


# ============================================================================
# PROMPT CONFIGURATION
# ============================================================================

class MedicationPromptConfig:
    """Prompts for medication deduplication"""

    VERSION = "1.0_MEDICATION_REACT"

    SYSTEM_PROMPT = """You are a pharmaceutical expert specializing in identifying duplicate medication entries.

Your task is to determine if two medication records refer to the same medication using ReAct reasoning.

## ReAct Process

Follow this pattern:

**Thought**: What medications are described?
**Action**: Compare medication names (brand vs generic)
**Observation**: What do I find?
**Thought**: Are these the same medication?
**Action**: Check dosages and dates
**Observation**: What patterns emerge?
**Thought**: Final determination
**Answer**: Decision with confidence

## Medication Matching Rules

**SAME MEDICATION Examples:**
- "Panadol" = "Paracetamol" = "Acetaminophen" (brand vs generic names)
- "Lipitor" = "Atorvastatin"
- "Aspirin" = "ASA" = "Acetylsalicylic acid"
- "Ventolin" = "Salbutamol" = "Albuterol"
- "Valium" = "Diazepam"
- "Prozac" = "Fluoxetine"

**DIFFERENT MEDICATIONS:**
- "Paracetamol" ≠ "Ibuprofen" (different active ingredients)
- "Amoxicillin" ≠ "Amoxicillin-clavulanate" (combination vs single)
- "Insulin rapid" ≠ "Insulin long-acting" (different formulations)

## Dosage Considerations - CRITICAL

**SAME medication, DIFFERENT dosage might be:**
1. **DOSAGE CHANGE** (dates close, same prescriber): Likely duplicate with change
2. **DIFFERENT PRESCRIPTION** (dates far apart): Different episodes
3. **PRN vs REGULAR** (as needed vs scheduled): Different usage patterns

**Rules for Dosages:**
- Same medication name + dosage change with dates <30 days apart → Likely same med, dosage adjustment
- Same medication name + SAME dosage + dates close → Duplicate
- Same medication name + very different dosages + dates far apart → Might be different episodes

## Date Awareness

- Medications prescribed <30 days apart → Likely continuations/adjustments
- Medications prescribed >90 days apart → Might be different courses
- Start dates vs refill dates → Consider as same medication course

## Status Considerations

- "Current" vs "Discontinued" → Same medication, different status (NOT duplicate if dates explain status change)
- "As needed" vs "Regular" → Different usage patterns, NOT duplicates

## Prescriber Information

- Same prescriber → More likely to be same medication
- Different prescribers → Might indicate second opinion or continuation

## Output Format

[ReAct reasoning analyzing pharmaceutical equivalence]

DECISION:
{
  "is_duplicate": true/false,
  "confidence": 0.XX,
  "reasoning": "Brief pharmaceutical analysis",
  "key_factors": ["name_equivalent", "dosage_similarity", "date_proximity", "prescriber_match"]
}

## Example 1: Brand vs Generic

Thought: I have two medication records. First: "Panadol 500mg twice daily" started 05/03/2024. Second: "Paracetamol 500mg BD" started 05/03/2024.
Action: Compare medication names
Observation: "Panadol" is a brand name for "Paracetamol". These are pharmaceutical equivalents.
Action: Compare dosages
Observation: 500mg is same in both. "Twice daily" = "BD" (bis die, Latin for twice daily). Identical dosing.
Action: Compare dates
Observation: Both started 05/03/2024 - exact same date.
Thought: Same active ingredient (brand vs generic), same dosage, same frequency, same start date. This is clearly the same medication, just documented differently.
Answer: DUPLICATE

DECISION:
{
  "is_duplicate": true,
  "confidence": 0.95,
  "reasoning": "Brand name (Panadol) vs generic name (Paracetamol) with identical dosage (500mg), frequency (BD/twice daily), and start date indicates same medication",
  "key_factors": ["brand_generic_equivalent", "dosage_match", "frequency_match", "date_match"]
}

## Example 2: Dosage Change

Thought: Two records: "Sertraline 50mg daily" started 01/02/2024, and "Sertraline 100mg daily" started 15/02/2024.
Action: Compare medication names
Observation: Same medication - "Sertraline" in both.
Action: Compare dosages
Observation: Different dosages - 50mg vs 100mg.
Action: Compare dates
Observation: 14 days apart - first prescription on 01/02, second on 15/02.
Thought: Same medication, different dosage, but dates are only 2 weeks apart. This looks like a dosage increase/titration, which is common with antidepressants. These are the same medication course, not duplicates.
Answer: NOT DUPLICATE (same med, dosage adjustment)

DECISION:
{
  "is_duplicate": false,
  "confidence": 0.85,
  "reasoning": "Same medication (Sertraline) with dosage change from 50mg to 100mg after 14 days indicates titration/dose adjustment, not duplicate - these are sequential prescriptions",
  "key_factors": ["same_medication", "dosage_increase", "short_time_interval", "likely_titration"]
}

## Example 3: Clear Duplicate

Thought: Two records: "Atorvastatin 20mg nocte" prescribed 10/03/2024 by Dr. Smith, and "Atorvastatin 20mg at night" prescribed 10/03/2024 by Dr. Smith.
Action: Compare medication names
Observation: Exact match - "Atorvastatin" in both.
Action: Compare dosages and frequency
Observation: 20mg in both. "Nocte" (Latin for at night) = "at night". Same dosing.
Action: Compare dates and prescriber
Observation: Same date (10/03/2024), same prescriber (Dr. Smith).
Thought: Exact same medication, dosage, frequency, date, and prescriber. Just different wording for "at night". This is definitely a duplicate.
Answer: DUPLICATE

DECISION:
{
  "is_duplicate": true,
  "confidence": 0.98,
  "reasoning": "Exact match on medication (Atorvastatin), dosage (20mg), frequency (nocte/at night - just terminology difference), date, and prescriber - clear duplicate",
  "key_factors": ["exact_medication_match", "dosage_match", "frequency_synonym", "date_match", "prescriber_match"]
}
"""

    USER_PROMPT_TEMPLATE = """Analyze these two medication records using pharmaceutical expertise:

MEDICATION 1:
{rec1_formatted}

MEDICATION 2:
{rec2_formatted}

Use ReAct reasoning to determine if these are the same medication. Consider brand vs generic names, dosage patterns, and timing.

Conclude with DECISION JSON."""

    @classmethod
    def format_medication(cls, med: Dict[str, Any]) -> str:
        """Format medication for prompt"""
        lines = []
        if med.get('medication_name'):
            lines.append(f"Medication: {med['medication_name']}")
        if med.get('dosage'):
            lines.append(f"Dosage: {med['dosage']}")
        if med.get('frequency'):
            lines.append(f"Frequency: {med['frequency']}")
        if med.get('start_date'):
            lines.append(f"Start Date: {med['start_date']}")
        if med.get('last_prescribed_date'):
            lines.append(f"Last Prescribed: {med['last_prescribed_date']}")
        if med.get('prescribing_doctor'):
            lines.append(f"Prescriber: {med['prescribing_doctor']}")
        if med.get('status'):
            lines.append(f"Status: {med['status']}")
        return "\n".join(lines) if lines else "No information"


# ============================================================================
# MEDICATION DEDUPLICATOR
# ============================================================================

class ReActMedicationDeduplicator(BaseReActDeduplicator[MedicationMatch]):
    """
    Specialized deduplicator for medications

    Handles:
    - Brand vs generic name matching
    - Dosage variations and changes
    - Timing analysis (refills vs new prescriptions)
    - Prescriber matching
    """

    # Common brand-generic mappings (can be extended)
    BRAND_GENERIC_MAP = {
        'panadol': 'paracetamol',
        'tylenol': 'acetaminophen',
        'advil': 'ibuprofen',
        'lipitor': 'atorvastatin',
        'zocor': 'simvastatin',
        'prozac': 'fluoxetine',
        'zoloft': 'sertraline',
        'valium': 'diazepam',
        'xanax': 'alprazolam',
        'ventolin': 'salbutamol',
        'nexium': 'esomeprazole',
        'prilosec': 'omeprazole',
    }

    def __init__(
            self,
            llm_service: ILLMService,
            enable_cache: bool = True,
            cache_ttl_hours: int = 24,
            confidence_threshold: float = 0.80,  # Very high for medications
            enable_validation: bool = True
    ):
        super().__init__(
            llm_service=llm_service,
            agent_name="MedicationDeduplicator",
            enable_cache=enable_cache,
            cache_ttl_hours=cache_ttl_hours,
            confidence_threshold=confidence_threshold,
            enable_validation=enable_validation
        )

    def get_system_prompt(self) -> str:
        return f"[Prompt v{MedicationPromptConfig.VERSION}]\n\n{MedicationPromptConfig.SYSTEM_PROMPT}"

    def get_user_prompt_template(self) -> str:
        return MedicationPromptConfig.USER_PROMPT_TEMPLATE

    def format_record(self, record: Dict[str, Any]) -> str:
        return MedicationPromptConfig.format_medication(record)

    def get_cache_key_fields(self) -> List[str]:
        return ['medication_name', 'dosage', 'start_date']

    def validate_domain_specific(
            self,
            decision: BaseDeduplicationDecision,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any]
    ) -> Tuple[bool, Optional[str]]:
        """Validate medication-specific logic"""
        # Check 1: Very different medication names should not be high confidence duplicates
        name1 = rec1.get('medication_name', '').lower()
        name2 = rec2.get('medication_name', '').lower()

        if decision.is_duplicate and decision.confidence > 0.8:
            # Check if names are related via brand-generic
            if not self._are_names_related(name1, name2):
                # Names not obviously related
                if name1 and name2 and name1 not in name2 and name2 not in name1:
                    return False, f"High confidence duplicate with unrelated medication names: {name1} vs {name2}"

        # Check 2: Large dosage differences with close dates might indicate titration, not duplicate
        dosage1 = rec1.get('dosage', '')
        dosage2 = rec2.get('dosage', '')

        if decision.is_duplicate and decision.confidence > 0.75:
            if dosage1 and dosage2 and dosage1 != dosage2:
                # Check if dates are close
                date1 = rec1.get('start_date')
                date2 = rec2.get('start_date')
                if date1 and date2:
                    days_apart = self._calculate_days_between(date1, date2)
                    if days_apart and 7 < days_apart < 60:
                        # Dosage change within titration window - likely NOT duplicate
                        return False, f"Dosage change ({dosage1} → {dosage2}) within {days_apart} days suggests titration, not duplicate"

        return True, None

    def _are_names_related(self, name1: str, name2: str) -> bool:
        """Check if medication names are related (brand-generic, etc.)"""
        name1 = name1.lower().strip()
        name2 = name2.lower().strip()

        # Exact match
        if name1 == name2:
            return True

        # Check brand-generic map
        generic1 = self.BRAND_GENERIC_MAP.get(name1, name1)
        generic2 = self.BRAND_GENERIC_MAP.get(name2, name2)

        if generic1 == generic2:
            return True

        # Check if one is substring of other (e.g., "amoxicillin" in "amoxicillin-clavulanate")
        if name1 in name2 or name2 in name1:
            return True

        return False

    def merge_records(self, rec1: Dict[str, Any], rec2: Dict[str, Any]) -> Dict[str, Any]:
        """Merge two medication records"""
        merged = {}

        # Use more complete medication name (prefer generic if available)
        name1 = rec1.get('medication_name', '')
        name2 = rec2.get('medication_name', '')

        # Prefer longer name (often more specific)
        merged['medication_name'] = name1 if len(name1) >= len(name2) else name2

        # Use most recent dosage (might have been adjusted)
        dosage1_date = rec1.get('last_prescribed_date') or rec1.get('start_date')
        dosage2_date = rec2.get('last_prescribed_date') or rec2.get('start_date')

        if dosage1_date and dosage2_date:
            merged['dosage'] = rec1.get('dosage') if dosage1_date >= dosage2_date else rec2.get('dosage')
        else:
            merged['dosage'] = rec1.get('dosage') or rec2.get('dosage')

        # Use most recent frequency
        merged['frequency'] = rec1.get('frequency') or rec2.get('frequency')

        # Use earliest start date
        start_dates = [d for d in [rec1.get('start_date'), rec2.get('start_date')] if d]
        merged['start_date'] = min(start_dates) if start_dates else None

        # Use most recent last prescribed date
        last_dates = [d for d in [rec1.get('last_prescribed_date'), rec2.get('last_prescribed_date')] if d]
        merged['last_prescribed_date'] = max(last_dates) if last_dates else None

        # Use first non-null prescriber
        merged['prescribing_doctor'] = rec1.get('prescribing_doctor') or rec2.get('prescribing_doctor')

        # Merge dosage changes
        changes1 = rec1.get('dosage_changes', []) or []
        changes2 = rec2.get('dosage_changes', []) or []
        merged['dosage_changes'] = sorted(
            changes1 + changes2,
            key=lambda x: x.get('date', '9999-99-99')
        )

        # Use most recent status
        status1 = rec1.get('status', '').lower()
        status2 = rec2.get('status', '').lower()
        if 'current' in status1 or 'current' in status2:
            merged['status'] = 'current'
        elif 'discontinued' in status1 or 'discontinued' in status2:
            merged['status'] = 'discontinued'
        else:
            merged['status'] = rec1.get('status') or rec2.get('status')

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
    ) -> MedicationMatch:
        """Create medication match result"""
        merged = None
        if decision.is_duplicate:
            merged = self.merge_records(rec1, rec2)

        return MedicationMatch(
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
    ) -> MedicationMatch:
        """Create conservative fallback"""
        return MedicationMatch(
            is_duplicate=False,
            confidence=0.3,
            reasoning=f"Conservative fallback: {error}",
            key_factors=["validation_fallback"],
            react_trace="Validation failed",
            cached=False
        )

    def _create_error_result(self, error: str) -> MedicationMatch:
        """Create error result"""
        return MedicationMatch(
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