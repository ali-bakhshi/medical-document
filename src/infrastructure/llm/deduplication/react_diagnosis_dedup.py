# src/infrastructure/llm/deduplication/react_diagnosis_dedup.py
"""
Diagnosis Deduplicator - Handles medical diagnosis terminology variations
Challenges: Same condition with different medical terms, date-aware deduplication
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

class DiagnosisMatch(BaseMatchResult):
    """Result of diagnosis comparison"""
    pass


# ============================================================================
# PROMPT CONFIGURATION
# ============================================================================

class DiagnosisPromptConfig:
    """Prompts for diagnosis deduplication"""

    VERSION = "1.0_DIAGNOSIS_REACT"

    SYSTEM_PROMPT = """You are a medical terminology expert specializing in identifying duplicate diagnosis entries.

Your task is to determine if two diagnosis records refer to the same medical condition using ReAct reasoning.

## ReAct Process

Follow this pattern:

**Thought**: What medical conditions are described?
**Action**: Compare medical terminology
**Observation**: What similarities/differences do I find?
**Thought**: Are these the same condition?
... repeat ...
**Answer**: Final decision

## Medical Terminology Matching

**SAME CONDITION Examples:**
- "Lumbar strain" = "Lower back strain" = "LS strain"
- "Cervical radiculopathy" = "Nerve root compression cervical spine"
- "Major depressive disorder" = "Depression" = "MDD"
- "Diabetes mellitus type 2" = "Type 2 diabetes" = "T2DM"

**DIFFERENT CONDITIONS:**
- "Acute appendicitis" ≠ "Chronic appendicitis"
- "Left knee pain" ≠ "Right knee pain"
- "Suspected fracture" ≠ "Confirmed fracture"

## Date Awareness - CRITICAL

**SAME diagnosis on DIFFERENT dates might be:**
1. **SAME EPISODE** (within 2-3 weeks): Likely duplicate, especially if same doctor
2. **DIFFERENT EPISODES** (>3 months apart): Might be recurrence, NOT duplicate
3. **PROGRESSION** (e.g., "suspected" → "confirmed"): Related but NOT duplicate

**Rules:**
- If dates differ by >90 days AND diagnosis is acute condition → NOT duplicate
- If dates close (<30 days) AND same/similar diagnosis → Likely duplicate
- Chronic conditions across time → Likely same condition

## Diagnosis Type Considerations

- **Primary vs Secondary**: Can be same condition, different classification
- **Suspected vs Confirmed**: Progression, NOT duplicate
- **Differential diagnoses**: Multiple possibilities, NOT duplicates of each other

## Output Format

[ReAct reasoning with medical terminology analysis]

DECISION:
{
  "is_duplicate": true/false,
  "confidence": 0.XX,
  "reasoning": "Brief medical terminology analysis",
  "key_factors": ["terminology_match", "date_proximity", "diagnosis_type"]
}

## Example

Thought: I have two diagnosis records. First: "Lumbar strain" on 05/03/2024, second: "Lower back muscle strain" on 07/03/2024.
Action: Compare medical terminology
Observation: "Lumbar" refers to lower back, "strain" is same as "muscle strain". These are medically equivalent terms.
Action: Compare dates
Observation: 05/03/2024 vs 07/03/2024 = 2 days apart
Thought: Same anatomical region, same condition type, dates only 2 days apart - this is clearly the same episode being described with slightly different terminology.
Answer: DUPLICATE

DECISION:
{
  "is_duplicate": true,
  "confidence": 0.92,
  "reasoning": "Medical terminology equivalent (lumbar = lower back, strain = muscle strain) with 2-day date proximity indicates same diagnosis episode",
  "key_factors": ["terminology_equivalent", "date_proximity", "same_anatomical_region"]
}
"""

    USER_PROMPT_TEMPLATE = """Analyze these two diagnosis records using medical terminology expertise:

DIAGNOSIS 1:
{rec1_formatted}

DIAGNOSIS 2:
{rec2_formatted}

Use ReAct reasoning and conclude with DECISION JSON."""

    @classmethod
    def format_diagnosis(cls, diag: Dict[str, Any]) -> str:
        """Format diagnosis for prompt"""
        lines = []
        if diag.get('condition'):
            lines.append(f"Condition: {diag['condition']}")
        if diag.get('diagnosis_date'):
            lines.append(f"Date: {diag['diagnosis_date']}")
        if diag.get('diagnosing_doctor'):
            lines.append(f"Doctor: {diag['diagnosing_doctor']}")
        if diag.get('diagnosis_type'):
            lines.append(f"Type: {diag['diagnosis_type']}")
        return "\n".join(lines) if lines else "No information"


# ============================================================================
# DIAGNOSIS DEDUPLICATOR
# ============================================================================

class ReActDiagnosisDeduplicator(BaseReActDeduplicator[DiagnosisMatch]):
    """
    Specialized deduplicator for medical diagnoses

    Handles:
    - Medical terminology variations
    - Date-aware deduplication
    - Diagnosis type (primary/secondary/suspected)
    - Anatomical location matching
    """

    def __init__(
            self,
            llm_service: ILLMService,
            enable_cache: bool = True,
            cache_ttl_hours: int = 24,
            confidence_threshold: float = 0.75,  # Higher for medical data
            enable_validation: bool = True
    ):
        super().__init__(
            llm_service=llm_service,
            agent_name="DiagnosisDeduplicator",
            enable_cache=enable_cache,
            cache_ttl_hours=cache_ttl_hours,
            confidence_threshold=confidence_threshold,
            enable_validation=enable_validation
        )

    def get_system_prompt(self) -> str:
        return f"[Prompt v{DiagnosisPromptConfig.VERSION}]\n\n{DiagnosisPromptConfig.SYSTEM_PROMPT}"

    def get_user_prompt_template(self) -> str:
        return DiagnosisPromptConfig.USER_PROMPT_TEMPLATE

    def format_record(self, record: Dict[str, Any]) -> str:
        return DiagnosisPromptConfig.format_diagnosis(record)

    def get_cache_key_fields(self) -> List[str]:
        return ['condition', 'diagnosis_date', 'diagnosis_type']

    def validate_domain_specific(
            self,
            decision: BaseDeduplicationDecision,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any]
    ) -> Tuple[bool, Optional[str]]:
        """Validate diagnosis-specific logic"""
        # Check 1: Very different dates with acute condition should not be high confidence duplicate
        date1 = rec1.get('diagnosis_date')
        date2 = rec2.get('diagnosis_date')

        if date1 and date2 and decision.is_duplicate and decision.confidence > 0.8:
            days_apart = self._calculate_days_between(date1, date2)
            if days_apart and days_apart > 90:
                # Check if acute condition
                condition = rec1.get('condition', '').lower()
                acute_keywords = ['acute', 'fracture', 'injury', 'trauma', 'sprain']
                if any(kw in condition for kw in acute_keywords):
                    return False, f"Acute condition with {days_apart} days apart unlikely to be duplicate"

        # Check 2: Suspected vs Confirmed should not be duplicates
        type1 = rec1.get('diagnosis_type', '').lower()
        type2 = rec2.get('diagnosis_type', '').lower()

        if decision.is_duplicate and decision.confidence > 0.7:
            if ('suspected' in type1 and 'confirmed' in type2) or ('suspected' in type2 and 'confirmed' in type1):
                return False, "Suspected vs confirmed diagnosis should not be duplicates"

        return True, None

    def merge_records(self, rec1: Dict[str, Any], rec2: Dict[str, Any]) -> Dict[str, Any]:
        """Merge two diagnosis records"""
        merged = {}

        # Use more specific condition name (longer)
        cond1 = rec1.get('condition', '')
        cond2 = rec2.get('condition', '')
        merged['condition'] = cond1 if len(cond1) >= len(cond2) else cond2

        # Use earliest diagnosis date
        dates = [d for d in [rec1.get('diagnosis_date'), rec2.get('diagnosis_date')] if d]
        merged['diagnosis_date'] = min(dates) if dates else None

        # Prefer confirmed over suspected
        type1 = rec1.get('diagnosis_type', '').lower()
        type2 = rec2.get('diagnosis_type', '').lower()
        if 'primary' in type1 or 'primary' in type2:
            merged['diagnosis_type'] = 'primary'
        elif 'confirmed' in type1:
            merged['diagnosis_type'] = rec1.get('diagnosis_type')
        elif 'confirmed' in type2:
            merged['diagnosis_type'] = rec2.get('diagnosis_type')
        else:
            merged['diagnosis_type'] = rec1.get('diagnosis_type') or rec2.get('diagnosis_type')

        # Use first non-null diagnosing doctor
        merged['diagnosing_doctor'] = rec1.get('diagnosing_doctor') or rec2.get('diagnosing_doctor')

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
    ) -> DiagnosisMatch:
        """Create diagnosis match result"""
        merged = None
        if decision.is_duplicate:
            merged = self.merge_records(rec1, rec2)

        return DiagnosisMatch(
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
    ) -> DiagnosisMatch:
        """Create conservative fallback"""
        return DiagnosisMatch(
            is_duplicate=False,
            confidence=0.3,
            reasoning=f"Conservative fallback: {error}",
            key_factors=["validation_fallback"],
            react_trace="Validation failed",
            cached=False
        )

    def _create_error_result(self, error: str) -> DiagnosisMatch:
        """Create error result"""
        return DiagnosisMatch(
            is_duplicate=False,
            confidence=0.0,
            reasoning=f"Error: {error}",
            key_factors=["error"],
            react_trace="Error occurred",
            cached=False
        )

    def _calculate_days_between(self, date1: str, date2: str) -> Optional[int]:
        """Calculate days between two dates in dd/mm/yyyy format"""
        try:
            from datetime import datetime
            d1 = datetime.strptime(date1, '%d/%m/%Y')
            d2 = datetime.strptime(date2, '%d/%m/%Y')
            return abs((d2 - d1).days)
        except:
            return None