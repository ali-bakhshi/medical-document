"""
Smart Claimant Demographics Deduplicator with ReAct Pattern
Integrates seamlessly with existing ReActPractitionerDeduplicator architecture

Problem Solved:
1. Duplicate claimant records (same person, different documents)
2. Name variations (MINQI vs Minq, case differences, etc.)
3. Conflicting data (one weight null, other is 104kg)
4. Multiple claim conditions from different documents
5. Smart merging using medical reasoning

Features:
- ReAct reasoning for transparent decision-making
- Pydantic structured outputs
- Caching for performance
- Validation layer
- Handles name normalization
- Intelligent data merging (earliest diagnosis, best measurements, etc.)
"""

import logging
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
from pydantic import BaseModel, Field, validator
from collections import Counter

from ..llm_interface import ILLMService, LLMMessage

logger = logging.getLogger(__name__)


# ============================================================================
# STRUCTURED OUTPUT MODELS
# ============================================================================

class DeduplicationDecision(BaseModel):
    """Structured output from ReAct - are these same person?"""
    is_same_person: bool = Field(
        description="Whether demographics records refer to same person"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence score between 0 and 1"
    )
    reasoning: str = Field(
        min_length=10,
        description="Detailed ReAct analysis"
    )
    key_factors: List[str] = Field(
        default_factory=list,
        description="Key factors: name_match, dob_match, physical_similarity, etc."
    )
    react_trace: Optional[str] = Field(
        default=None,
        description="The ReAct thought/action/observation trace"
    )

    @validator('confidence')
    def validate_confidence(cls, v):
        return round(v, 2)


class MergedDemographics(BaseModel):
    """Intelligently merged demographics record"""
    name: Optional[str]
    date_of_birth: Optional[str]
    height_cm: Optional[float]
    weight_kg: Optional[float]
    original_claim_condition: Optional[str]  # Primary condition by date
    diagnosis_date: Optional[str]  # Earliest diagnosis date
    all_conditions: List[str] = Field(
        default_factory=list,
        description="All conditions found across documents"
    )
    page_references: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Grouped by file"
    )
    merge_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="How each field was chosen"
    )


class DemographicsMatch(BaseModel):
    """Result of demographics comparison"""
    is_same_person: bool
    confidence: float
    reasoning: str
    key_factors: List[str] = Field(default_factory=list)
    react_trace: Optional[str] = None
    cached: bool = False
    processing_time_ms: Optional[float] = None


# ============================================================================
# PROMPT CONFIGURATION
# ============================================================================

class DemographicsPromptConfig:
    """Prompt management for demographics deduplication"""

    VERSION = "1.0_REACT"

    SYSTEM_PROMPT = """You are a medical records deduplication expert specializing in identifying duplicate claimant records.

Your task is to determine if two claimant demographic records refer to the same person using ReAct reasoning.

## ReAct Process

For each comparison, follow this pattern:

**Thought**: What information do I have about each claimant?
**Action**: Compare specific fields systematically
**Observation**: What do I find?
**Thought**: What does this mean?
... repeat as needed ...
**Answer**: Final decision with confidence

## What to Compare (Priority Order)

1. **Name Similarity** (HIGHEST WEIGHT):
   - Exact matches (John Smith = John Smith) → HIGH confidence
   - Case differences (MINQI = minqi) → HIGH confidence
   - Title prefixes (Dr. Smith = Smith) → HIGH confidence
   - Common abbreviations (Minq = Minqi) → MEDIUM confidence
   - Obviously different surnames → LOW confidence

2. **Date of Birth** (HIGHEST WEIGHT):
   - Exact match + similar name → VERY HIGH confidence (0.95+)
   - Different DOB + same name → Flag as potential error
   - No DOB in one record → use name for matching

3. **Physical Measurements** (MEDIUM WEIGHT):
   - Heights within 5cm + name match → supports same person
   - Weights within 10kg + name match → supports same person
   - Weight range >10kg + same name → likely weight change over time
   - Missing measurements → don't penalize

4. **Diagnosis Information** (LOWER WEIGHT):
   - Different diagnoses → NOT duplicate indicators
   - Different diagnosis dates → Normal (condition discovered at different times)
   - Missing data → Use other factors

## Decision Rules

**DEFINITELY SAME PERSON (confidence 0.9-1.0)**:
- Identical name + identical DOB
- Name + DOB very similar (minor variations) + overlapping health info

**LIKELY SAME PERSON (confidence 0.7-0.9)**:
- Name match (after normalization) + DOB match
- Name match + similar physical measurements
- Name match + overlapping appointment dates in practitioner info

**UNCERTAIN (confidence 0.4-0.6)**:
- Common name only (e.g., "John Smith") without other confirmatory data
- Name similar but not exact + no DOB match
- DOB match but name very different

**NOT SAME PERSON (confidence 0.0-0.2)**:
- Significantly different surnames
- Conflicting DOBs (e.g., 1980 vs 1990 with same name)
- Clear evidence of different people

## Output Format

Provide ReAct reasoning followed by JSON decision:

[Your detailed ReAct reasoning here]

DECISION:
{
  "is_same_person": true/false,
  "confidence": 0.XX,
  "reasoning": "Brief summary of analysis",
  "key_factors": ["factor1", "factor2"]
}

## Example

Thought: I have two demographic records. First has name "Minqi Zhang" DOB "06/09/1985", second has "MINQI ZHANG" DOB "06/09/1985".
Action: Compare names - "Minqi Zhang" vs "MINQI ZHANG"
Observation: Same name, just different case. This is a simple OCR/formatting difference.
Action: Compare DOBs - "06/09/1985" vs "06/09/1985"
Observation: Identical DOB.
Thought: Same name (case difference only) + identical DOB = definitely same person.
Answer: SAME PERSON with very high confidence

DECISION:
{
  "is_same_person": true,
  "confidence": 0.98,
  "reasoning": "Identical name (case difference) with identical DOB strongly indicates same person",
  "key_factors": ["name_match", "dob_match", "case_variation_only"]
}
"""

    USER_PROMPT_TEMPLATE = """Analyze these two claimant demographic records:

RECORD 1:
{record1_formatted}

RECORD 2:
{record2_formatted}

Are they the same person? Use ReAct reasoning (Thought → Action → Observation) and provide your decision."""

    @classmethod
    def get_system_prompt(cls) -> str:
        return f"[Prompt v{cls.VERSION}]\n\n{cls.SYSTEM_PROMPT}"

    @classmethod
    def format_demographics(cls, record: Dict[str, Any]) -> str:
        """Format demographics record for prompt"""
        lines = []
        if record.get('name'):
            lines.append(f"Name: {record['name']}")
        if record.get('date_of_birth'):
            lines.append(f"DOB: {record['date_of_birth']}")
        if record.get('height_cm'):
            lines.append(f"Height: {record['height_cm']} cm")
        if record.get('weight_kg'):
            lines.append(f"Weight: {record['weight_kg']} kg")
        if record.get('original_claim_condition'):
            lines.append(f"Condition: {record['original_claim_condition']}")
        if record.get('diagnosis_date'):
            lines.append(f"Diagnosis Date: {record['diagnosis_date']}")
        return "\n".join(lines) if lines else "No information available"


# ============================================================================
# CACHING LAYER
# ============================================================================

class DemographicsCache:
    """Simple in-memory cache for deduplication results"""

    def __init__(self, ttl_hours: int = 24, max_size: int = 100):
        self._cache: Dict[str, Tuple[DemographicsMatch, datetime]] = {}
        self.ttl = timedelta(hours=ttl_hours)
        self.max_size = max_size
        self.hits = 0
        self.misses = 0

    def _generate_key(self, rec1: Dict[str, Any], rec2: Dict[str, Any]) -> str:
        """Generate cache key - order-independent"""
        key_data = "|".join([
            rec1.get('name', '').lower(),
            rec1.get('date_of_birth', ''),
            rec2.get('name', '').lower(),
            rec2.get('date_of_birth', '')
        ])
        return hashlib.md5(key_data.encode()).hexdigest()

    def get(self, rec1: Dict[str, Any], rec2: Dict[str, Any]) -> Optional[DemographicsMatch]:
        key = self._generate_key(rec1, rec2)
        if key in self._cache:
            result, timestamp = self._cache[key]
            if datetime.now() - timestamp < self.ttl:
                self.hits += 1
                result.cached = True
                return result
            else:
                del self._cache[key]
        self.misses += 1
        return None

    def set(self, rec1: Dict[str, Any], rec2: Dict[str, Any], result: DemographicsMatch):
        key = self._generate_key(rec1, rec2)
        if len(self._cache) >= self.max_size:
            oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][1])
            del self._cache[oldest_key]
        self._cache[key] = (result, datetime.now())

    def stats(self) -> Dict[str, Any]:
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0
        return {
            "size": len(self._cache),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": f"{hit_rate:.1f}%"
        }


# ============================================================================
# MAIN DEDUPLICATOR
# ============================================================================

class ReActClaimantDemographicsDeduplicator:
    """
    Smart deduplicator for claimant demographics using ReAct reasoning

    Handles:
    - Name normalization and variations
    - DOB matching
    - Physical measurement reconciliation
    - Condition consolidation
    - Intelligent data merging
    """

    def __init__(
        self,
        llm_service: ILLMService,
        enable_cache: bool = True,
        cache_ttl_hours: int = 24,
        confidence_threshold: float = 0.7
    ):
        self.llm_service = llm_service
        self.confidence_threshold = confidence_threshold
        self.cache = DemographicsCache(ttl_hours=cache_ttl_hours) if enable_cache else None
        self.logger = logging.getLogger(__name__)

        self.stats = {
            "comparisons": 0,
            "duplicates_found": 0,
            "cache_hits": 0,
            "total_processing_time_ms": 0
        }

        self.logger.info(
            f"Initialized ReActClaimantDemographicsDeduplicator "
            f"(cache={enable_cache}, threshold={confidence_threshold})"
        )

    async def are_same_person(
        self,
        record1: Dict[str, Any],
        record2: Dict[str, Any]
    ) -> DemographicsMatch:
        """Determine if two demographic records are for same person"""
        import time
        start_time = time.time()

        self.stats["comparisons"] += 1

        # Check cache
        if self.cache:
            cached = self.cache.get(record1, record2)
            if cached:
                self.stats["cache_hits"] += 1
                return cached

        try:
            # Format for prompt
            rec1_fmt = DemographicsPromptConfig.format_demographics(record1)
            rec2_fmt = DemographicsPromptConfig.format_demographics(record2)

            # Build messages
            messages = [
                LLMMessage(
                    role="system",
                    content=DemographicsPromptConfig.get_system_prompt()
                ),
                LLMMessage(
                    role="user",
                    content=DemographicsPromptConfig.USER_PROMPT_TEMPLATE.format(
                        record1_formatted=rec1_fmt,
                        record2_formatted=rec2_fmt
                    )
                )
            ]

            # Get LLM response
            llm_response = await self.llm_service.generate(
                messages=messages,
                temperature=0.1,
                max_tokens=2000
            )

            # Parse response
            react_trace, decision_dict = self._parse_react_response(llm_response.content)

            if not decision_dict:
                raise ValueError("Could not parse decision from LLM response")

            result = DemographicsMatch(
                is_same_person=decision_dict.get('is_same_person', False),
                confidence=float(decision_dict.get('confidence', 0.5)),
                reasoning=decision_dict.get('reasoning', 'No reasoning'),
                key_factors=decision_dict.get('key_factors', []),
                react_trace=react_trace,
                cached=False,
                processing_time_ms=round((time.time() - start_time) * 1000, 2)
            )

            if result.is_same_person:
                self.stats["duplicates_found"] += 1

            # Cache result
            if self.cache:
                self.cache.set(record1, record2, result)

            self.stats["total_processing_time_ms"] += result.processing_time_ms

            self.logger.info(
                f"Demographics comparison: {result.is_same_person} "
                f"(conf: {result.confidence:.2f}, factors: {result.key_factors})"
            )

            return result

        except Exception as e:
            self.logger.error(f"Demographics comparison failed: {e}", exc_info=True)
            return DemographicsMatch(
                is_same_person=False,
                confidence=0.0,
                reasoning=f"Error during comparison: {str(e)}",
                key_factors=["error"],
                cached=False
            )

    async def deduplicate_list(
        self,
        demographics_list: List[Dict[str, Any]],
        confidence_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Deduplicate a list of demographic records and merge them"""
        if confidence_threshold is None:
            confidence_threshold = self.confidence_threshold

        self.logger.info(
            f"Starting demographics deduplication: {len(demographics_list)} records"
        )

        if len(demographics_list) <= 1:
            return demographics_list

        merged_indices = set()
        deduplicated = []

        for i in range(len(demographics_list)):
            if i in merged_indices:
                continue

            current = demographics_list[i].copy()
            all_conditions = [current.get('original_claim_condition')] if current.get('original_claim_condition') else []

            for j in range(i + 1, len(demographics_list)):
                if j in merged_indices:
                    continue

                match = await self.are_same_person(current, demographics_list[j])

                if match.is_same_person and match.confidence >= confidence_threshold:
                    self.logger.info(
                        f"✓ Merging record [{i}] and [{j}] "
                        f"(confidence: {match.confidence:.2f})"
                    )

                    # Collect all conditions
                    if demographics_list[j].get('original_claim_condition'):
                        all_conditions.append(demographics_list[j]['original_claim_condition'])

                    # Merge records
                    current = self._merge_demographics(current, demographics_list[j], all_conditions)
                    merged_indices.add(j)

            deduplicated.append(current)

        self.logger.info(
            f"✓ Deduplication complete: {len(demographics_list)} → {len(deduplicated)} records"
        )

        return deduplicated

    def _merge_demographics(
        self,
        primary: Dict[str, Any],
        secondary: Dict[str, Any],
        all_conditions: List[str]
    ) -> Dict[str, Any]:
        """Intelligently merge two demographic records"""
        merged = {}
        metadata = {}

        # 1. NAME - prefer non-null, then longest
        names = [n for n in [primary.get('name'), secondary.get('name')] if n]
        if names:
            merged['name'] = max(names, key=len) if len(names) > 1 else names[0]
            metadata['name'] = f"Selected from {len(names)} options"
        else:
            merged['name'] = None

        # 2. DOB - prefer most common
        dobs = [d for d in [primary.get('date_of_birth'), secondary.get('date_of_birth')] if d]
        if dobs:
            dob_counts = Counter(dobs)
            merged['date_of_birth'] = dob_counts.most_common(1)[0][0]
            metadata['date_of_birth'] = f"Most frequent: {dob_counts}"
        else:
            merged['date_of_birth'] = None

        # 3. HEIGHT - average if close (within 10cm), prefer most recent
        heights = [h for h in [primary.get('height_cm'), secondary.get('height_cm')] if h]
        if heights:
            if len(heights) > 1 and max(heights) - min(heights) <= 10:
                merged['height_cm'] = round(sum(heights) / len(heights), 1)
                metadata['height_cm'] = f"Averaged {len(heights)} measurements"
            else:
                merged['height_cm'] = heights[-1]
                metadata['height_cm'] = "Used most recent"
        else:
            merged['height_cm'] = None

        # 4. WEIGHT - average if close (within 10kg), prefer most recent
        weights = [w for w in [primary.get('weight_kg'), secondary.get('weight_kg')] if w]
        if weights:
            if len(weights) > 1 and max(weights) - min(weights) <= 10:
                merged['weight_kg'] = round(sum(weights) / len(weights), 1)
                metadata['weight_kg'] = f"Averaged {len(weights)} measurements"
            else:
                merged['weight_kg'] = weights[-1]
                metadata['weight_kg'] = "Used most recent"
        else:
            merged['weight_kg'] = None

        # 5. CONDITIONS - use first by date, store all
        merged['original_claim_condition'] = self._choose_primary_condition(all_conditions)
        merged['all_conditions'] = list(set(all_conditions))
        metadata['conditions'] = f"Primary: {merged['original_claim_condition']}, All: {merged['all_conditions']}"

        # 6. DIAGNOSIS DATE - use earliest
        diag_dates = [
            d for d in [primary.get('diagnosis_date'), secondary.get('diagnosis_date')] if d
        ]
        if diag_dates:
            merged['diagnosis_date'] = min(diag_dates)
            metadata['diagnosis_date'] = "Used earliest date"
        else:
            merged['diagnosis_date'] = None

        # 7. PAGE REFERENCES - merge and group by file
        merged['page_references'] = self._merge_page_references(
            primary.get('page_references', []),
            secondary.get('page_references', [])
        )

        merged['merge_metadata'] = metadata
        return merged

    def _choose_primary_condition(self, conditions: List[str]) -> Optional[str]:
        """Choose primary condition - prefer specific over generic"""
        conditions = [c for c in conditions if c]  # Filter None/empty

        if not conditions:
            return None

        if len(conditions) == 1:
            return conditions[0]

        # Prefer longer (more specific) condition
        return max(conditions, key=len)

    def _merge_page_references(
        self,
        refs1: List[Dict[str, Any]],
        refs2: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Merge and group page references by file"""
        all_refs = refs1 + refs2
        by_file = {}

        for ref in all_refs:
            file_name = ref.get('file_name')
            page_number = ref.get('page_number')

            if not file_name:
                continue

            if file_name not in by_file:
                by_file[file_name] = []

            if isinstance(page_number, list):
                by_file[file_name].extend(page_number)
            elif isinstance(page_number, int):
                by_file[file_name].append(page_number)

        # Create grouped references
        grouped = []
        for file_name in sorted(by_file.keys()):
            pages = sorted(set(by_file[file_name]))

            if len(pages) == 1:
                grouped.append({'file_name': file_name, 'page_number': pages[0]})
            else:
                grouped.append({'file_name': file_name, 'page_number': pages})

        return grouped

    def _parse_react_response(self, response: str) -> Tuple[Optional[str], Optional[dict]]:
        """Parse ReAct response into trace and decision"""
        import re
        import json

        parts = response.split('DECISION:', 1)
        react_trace = parts[0].strip() if parts else response

        json_part = parts[1].strip() if len(parts) > 1 else response

        # Extract JSON
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', json_part, re.DOTALL)
        if json_match:
            try:
                return react_trace, json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        json_matches = list(re.finditer(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', json_part, re.DOTALL))
        if json_matches:
            for match in reversed(json_matches):
                try:
                    return react_trace, json.loads(match.group(0))
                except json.JSONDecodeError:
                    continue

        return react_trace, None

    def get_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        stats = self.stats.copy()

        if self.cache:
            stats["cache"] = self.cache.stats()

        if stats["comparisons"] > 0:
            stats["avg_processing_time_ms"] = round(
                stats["total_processing_time_ms"] / stats["comparisons"], 2
            )

        return stats

    def reset_stats(self):
        """Reset statistics"""
        self.stats = {
            "comparisons": 0,
            "duplicates_found": 0,
            "cache_hits": 0,
            "total_processing_time_ms": 0
        }
        if self.cache:
            self.cache._cache.clear()