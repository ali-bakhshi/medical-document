"""
Enhanced ReAct Agent for Practitioner Deduplication
Production-ready with ReAct reasoning, structured outputs, caching, validation, and prompt management

Improvements:
1. PRESERVES ReAct (Reasoning + Acting) pattern for transparent decision-making
2. Structured Output Parsing with Pydantic
3. Prompt management in config
4. Validation layer with fallbacks
5. Caching for performance
6. Better error handling
"""
import logging
import hashlib
import json
import re
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from pydantic import BaseModel, Field, validator
from pathlib import Path

from ..llm_interface import ILLMService, LLMMessage

logger = logging.getLogger(__name__)


# ============================================================================
# STRUCTURED OUTPUT MODELS (Best Practice #1)
# ============================================================================

class DeduplicationDecision(BaseModel):
    """Structured output from ReAct LLM - enforces schema"""
    is_duplicate: bool = Field(
        description="Whether practitioners are duplicates"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence score between 0 and 1"
    )
    reasoning: str = Field(
        min_length=10,
        description="Detailed explanation of the decision"
    )
    key_factors: List[str] = Field(
        default_factory=list,
        description="Key factors that influenced the decision"
    )
    react_trace: Optional[str] = Field(
        default=None,
        description="The ReAct thought/action/observation trace"
    )

    @validator('confidence')
    def validate_confidence(cls, v):
        """Ensure confidence is reasonable"""
        if v < 0 or v > 1:
            raise ValueError("Confidence must be between 0 and 1")
        return round(v, 2)


class PractitionerMatch(BaseModel):
    """Result of practitioner matching with validation"""
    is_duplicate: bool
    confidence: float
    reasoning: str
    key_factors: List[str] = Field(default_factory=list)
    react_trace: Optional[str] = None  # The ReAct reasoning chain
    merged_record: Optional[Dict[str, Any]] = None
    cached: bool = Field(default=False, description="Whether result came from cache")
    processing_time_ms: Optional[float] = None


# ============================================================================
# PROMPT CONFIGURATION (Best Practice #2) - WITH REACT PATTERN
# ============================================================================

class PromptConfig:
    """Centralized prompt management with ReAct pattern - easy to version and A/B test"""

    # Version for tracking changes
    VERSION = "2.1_REACT"

    # ReAct system prompt - preserves reasoning pattern
    SYSTEM_PROMPT = """You are an expert medical records analyst specializing in identifying duplicate practitioner entries.

Your task is to determine if two practitioner records refer to the same person/entity using a ReAct (Reasoning + Acting) approach.

## ReAct Process

For each comparison, follow this pattern:

**Thought**: Analyze what information you have and what you need to check
**Action**: Compare specific fields or patterns
**Observation**: Note what you found
**Thought**: Reason about the observation
... repeat as needed ...
**Answer**: Final decision with confidence

## What to Compare

1. **Names**:
   - Exact matches
   - Variations (Dr. Smith vs Smith vs Dr. J. Smith)
   - Nicknames, abbreviations, titles
   - Spelling mistakes, OCR errors

2. **Titles/Roles**:
   - GP, Specialist, Consultant
   - Specific specialties (Orthopedic, Cardiology, etc.)
   - Credentials (FRACGP, MBBS, etc.)

3. **Dates**:
   - Overlapping appointment dates
   - Timeline consistency

4. **Context Clues**:
   - Same institution/practice
   - Geographic location
   - Referral patterns

## Decision Rules

**DUPLICATE if**:
- Same surname + same specialty + overlapping dates (HIGH confidence 0.8-1.0)
- Same full name (even different titles) (HIGH confidence 0.8-1.0)
- Very similar name + same location + same dates (MEDIUM-HIGH confidence 0.6-0.8)

**NOT DUPLICATE if**:
- Different surnames (unless clearly married name change)
- Different specialties AND different dates
- Clear evidence of different people (different locations, etc.)

**UNCERTAIN if**:
- Common surname only + limited other info (LOW confidence 0.3-0.5)
- Conflicting information

## Output Format

You must respond with your ReAct reasoning followed by a JSON decision block:

[Your ReAct reasoning here with Thought/Action/Observation pattern]

DECISION:
{
  "is_duplicate": true/false,
  "confidence": 0.XX,
  "reasoning": "Brief summary of your ReAct analysis",
  "key_factors": ["factor1", "factor2", "factor3"]
}

Be conservative - when uncertain, return lower confidence.

## Example Response Format:

Thought: I need to check if these records refer to the same person. Starting with names.
Action: Compare names - "Dr. Sarah Johnson" vs "Sarah Johnson"
Observation: Same full name, one has "Dr." title, one doesn't. This is common variation.
Thought: The names match. Now I should check roles.
Action: Compare roles - "GP" vs "General Practitioner"
Observation: These are the same role, just different terminology (GP = General Practitioner).
Thought: Names and roles match. Check dates for overlap.
Action: Compare date ranges
Observation: First appointments are March and April 2024, most recent are May 2024. These overlap.
Thought: Same name, same role, overlapping dates - this is clearly the same person.
Answer: DUPLICATE

DECISION:
{
  "is_duplicate": true,
  "confidence": 0.95,
  "reasoning": "Identical name with same role (GP) and overlapping appointment dates strongly indicate same person",
  "key_factors": ["name_match", "role_equivalent", "date_overlap"]
}
"""

    # User prompt template
    USER_PROMPT_TEMPLATE = """Analyze these two practitioners using the ReAct process:

Practitioner 1:
{p1_formatted}

Practitioner 2:
{p2_formatted}

Follow the ReAct pattern (Thought → Action → Observation) and conclude with the DECISION JSON block."""

    @classmethod
    def get_system_prompt(cls) -> str:
        """Get versioned system prompt with ReAct pattern"""
        return f"[Prompt v{cls.VERSION}]\n\n{cls.SYSTEM_PROMPT}"

    @classmethod
    def format_practitioner(cls, p: Dict[str, Any]) -> str:
        """Format practitioner for prompt"""
        lines = []
        if p.get('provider_name'):
            lines.append(f"Name: {p['provider_name']}")
        if p.get('title_role'):
            lines.append(f"Role: {p['title_role']}")
        if p.get('date_of_first_appointment'):
            lines.append(f"First appointment: {p['date_of_first_appointment']}")
        if p.get('date_of_most_recent_appointment'):
            lines.append(f"Most recent: {p['date_of_most_recent_appointment']}")
        if p.get('consultation_type'):
            lines.append(f"Type: {p['consultation_type']}")
        return "\n".join(lines) if lines else "No information available"


# ============================================================================
# CACHING LAYER (Best Practice #4)
# ============================================================================

class ComparisonCache:
    """Simple in-memory cache for deduplication results"""

    def __init__(self, ttl_hours: int = 24, max_size: int = 1000):
        self._cache: Dict[str, tuple[PractitionerMatch, datetime]] = {}
        self.ttl = timedelta(hours=ttl_hours)
        self.max_size = max_size
        self.hits = 0
        self.misses = 0

    def _generate_key(self, p1: Dict[str, Any], p2: Dict[str, Any]) -> str:
        """Generate cache key from practitioner data"""
        # Use sorted tuple to ensure order-independent caching
        names = tuple(sorted([
            p1.get('provider_name', ''),
            p2.get('provider_name', '')
        ]))
        roles = tuple(sorted([
            p1.get('title_role', ''),
            p2.get('title_role', '')
        ]))

        # Create hash from key components
        key_data = f"{names}|{roles}"
        return hashlib.md5(key_data.encode()).hexdigest()

    def get(self, p1: Dict[str, Any], p2: Dict[str, Any]) -> Optional[PractitionerMatch]:
        """Get cached result if available and fresh"""
        key = self._generate_key(p1, p2)

        if key in self._cache:
            result, timestamp = self._cache[key]

            # Check if expired
            if datetime.now() - timestamp < self.ttl:
                self.hits += 1
                result.cached = True
                logger.debug(f"Cache HIT: {key[:8]}...")
                return result
            else:
                # Expired, remove
                del self._cache[key]

        self.misses += 1
        logger.debug(f"Cache MISS: {key[:8]}...")
        return None

    def set(self, p1: Dict[str, Any], p2: Dict[str, Any], result: PractitionerMatch):
        """Store result in cache"""
        key = self._generate_key(p1, p2)

        # Evict oldest if at capacity
        if len(self._cache) >= self.max_size:
            oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][1])
            del self._cache[oldest_key]

        self._cache[key] = (result, datetime.now())
        logger.debug(f"Cache SET: {key[:8]}...")

    def clear(self):
        """Clear cache"""
        self._cache.clear()
        self.hits = 0
        self.misses = 0

    def stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0

        return {
            "size": len(self._cache),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": f"{hit_rate:.1f}%",
            "max_size": self.max_size
        }


# ============================================================================
# VALIDATION LAYER (Best Practice #3)
# ============================================================================

class ResultValidator:
    """Validates and sanitizes deduplication results"""

    @staticmethod
    def validate_decision(
        decision: DeduplicationDecision,
        p1: Dict[str, Any],
        p2: Dict[str, Any]
    ) -> tuple[bool, Optional[str]]:
        """
        Validate decision makes sense given the inputs
        Returns: (is_valid, error_message)
        """
        # Check 1: If names are completely different, confidence should be low
        name1 = p1.get('provider_name', '').lower()
        name2 = p2.get('provider_name', '').lower()

        if name1 and name2:
            # Extract surnames
            surname1 = name1.split()[-1] if name1.split() else ''
            surname2 = name2.split()[-1] if name2.split() else ''

            # Different surnames with high confidence duplicate is suspicious
            if surname1 != surname2 and decision.is_duplicate and decision.confidence > 0.7:
                return False, "High confidence duplicate with different surnames"

        # Check 2: Very different roles should not be high confidence duplicates
        role1 = p1.get('title_role', '').lower()
        role2 = p2.get('title_role', '').lower()

        if role1 and role2 and decision.is_duplicate:
            # Check for obviously different specialties
            different_specialties = [
                ('cardiologist', 'orthopedic'),
                ('gp', 'specialist'),
                ('surgeon', 'physiotherapist')
            ]

            for spec1, spec2 in different_specialties:
                if (spec1 in role1 and spec2 in role2) or (spec2 in role1 and spec1 in role2):
                    if decision.confidence > 0.6:
                        return False, f"High confidence with different specialties: {role1} vs {role2}"

        # Check 3: Reasoning should not be too short
        if len(decision.reasoning) < 20:
            return False, "Reasoning too brief"

        # Check 4: Key factors should be provided
        if decision.confidence > 0.7 and not decision.key_factors:
            return False, "High confidence decision needs key factors"

        return True, None

    @staticmethod
    def apply_fallback(
        p1: Dict[str, Any],
        p2: Dict[str, Any],
        error: str
    ) -> PractitionerMatch:
        """Apply conservative fallback when validation fails"""
        logger.warning(f"Validation failed: {error}. Applying fallback.")

        return PractitionerMatch(
            is_duplicate=False,
            confidence=0.3,
            reasoning=f"Conservative fallback due to validation issue: {error}",
            key_factors=["validation_fallback"],
            react_trace="Validation failed - fallback applied",
            cached=False
        )


# ============================================================================
# REACT RESPONSE PARSER
# ============================================================================

class ReActResponseParser:
    """Parse ReAct responses that include reasoning traces"""

    @staticmethod
    def parse_react_response(response: str) -> tuple[Optional[str], Optional[dict]]:
        """
        Parse ReAct response into trace and decision JSON
        Returns: (react_trace, decision_dict)
        """
        # Split by DECISION: marker
        parts = response.split('DECISION:', 1)

        if len(parts) == 2:
            react_trace = parts[0].strip()
            json_part = parts[1].strip()
        else:
            # No explicit DECISION marker, try to find JSON at end
            react_trace = response
            json_part = response

        # Extract JSON from the response
        decision_dict = ReActResponseParser._extract_json(json_part)

        return react_trace, decision_dict

    @staticmethod
    def _extract_json(content: str) -> Optional[dict]:
        """Extract JSON from content that might have markdown or extra text"""
        # Try to find JSON in markdown code blocks
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # Try to find raw JSON (last occurrence)
        json_matches = list(re.finditer(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', content, re.DOTALL))
        if json_matches:
            # Try from last to first
            for match in reversed(json_matches):
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    continue

        return None

    @staticmethod
    def create_structured_decision(
        react_trace: str,
        decision_dict: dict
    ) -> DeduplicationDecision:
        """Create structured decision from parsed response"""
        return DeduplicationDecision(
            is_duplicate=decision_dict.get('is_duplicate', False),
            confidence=float(decision_dict.get('confidence', 0.5)),
            reasoning=decision_dict.get('reasoning', 'No reasoning provided'),
            key_factors=decision_dict.get('key_factors', []),
            react_trace=react_trace
        )


# ============================================================================
# MAIN DEDUPLICATOR CLASS WITH REACT
# ============================================================================

class ReActPractitionerDeduplicator:
    """
    Production-ready ReAct agent for practitioner deduplication

    Features:
    - ReAct (Reasoning + Acting) pattern for transparent decisions
    - Structured output parsing
    - Prompt versioning
    - Result validation
    - Intelligent caching
    - Performance monitoring
    """

    def __init__(
        self,
        llm_service: ILLMService,
        enable_cache: bool = True,
        cache_ttl_hours: int = 24,
        confidence_threshold: float = 0.7,
        enable_validation: bool = True
    ):
        self.llm_service = llm_service
        self.confidence_threshold = confidence_threshold
        self.enable_validation = enable_validation
        self.logger = logging.getLogger(__name__)

        # Initialize cache
        self.cache = ComparisonCache(ttl_hours=cache_ttl_hours) if enable_cache else None

        # Performance tracking
        self.stats = {
            "comparisons": 0,
            "duplicates_found": 0,
            "cache_hits": 0,
            "validation_failures": 0,
            "total_processing_time_ms": 0
        }

        self.logger.info(
            f"Initialized ReActPractitionerDeduplicator "
            f"(ReAct=enabled, cache={enable_cache}, validation={enable_validation}, "
            f"threshold={confidence_threshold})"
        )

    async def are_duplicates(
        self,
        practitioner1: Dict[str, Any],
        practitioner2: Dict[str, Any]
    ) -> PractitionerMatch:
        """
        Determine if two practitioners are duplicates using ReAct reasoning
        """
        import time
        start_time = time.time()

        self.stats["comparisons"] += 1

        # Check cache first
        if self.cache:
            cached_result = self.cache.get(practitioner1, practitioner2)
            if cached_result:
                self.stats["cache_hits"] += 1
                return cached_result

        try:
            # Format practitioners for prompt
            p1_formatted = PromptConfig.format_practitioner(practitioner1)
            p2_formatted = PromptConfig.format_practitioner(practitioner2)

            # Build messages with ReAct prompt
            messages = [
                LLMMessage(
                    role="system",
                    content=PromptConfig.get_system_prompt()
                ),
                LLMMessage(
                    role="user",
                    content=PromptConfig.USER_PROMPT_TEMPLATE.format(
                        p1_formatted=p1_formatted,
                        p2_formatted=p2_formatted
                    )
                )
            ]

            # Get LLM response (NOT structured - we need the ReAct trace)
            llm_response = await self.llm_service.generate(
                messages=messages,
                temperature=0.1,
                max_tokens=2000
            )

            # Parse ReAct response
            react_trace, decision_dict = ReActResponseParser.parse_react_response(
                llm_response.content
            )

            if not decision_dict:
                raise ValueError("Could not parse decision from LLM response")

            # Create structured decision
            response = ReActResponseParser.create_structured_decision(
                react_trace=react_trace,
                decision_dict=decision_dict
            )

            # Log the ReAct trace for transparency
            self.logger.debug(f"ReAct Trace:\n{react_trace}")

            # Validate result
            if self.enable_validation:
                is_valid, error = ResultValidator.validate_decision(
                    response, practitioner1, practitioner2
                )

                if not is_valid:
                    self.stats["validation_failures"] += 1
                    result = ResultValidator.apply_fallback(
                        practitioner1, practitioner2, error
                    )

                    # Cache fallback too
                    if self.cache:
                        self.cache.set(practitioner1, practitioner2, result)

                    return result

            # Create result
            result = PractitionerMatch(
                is_duplicate=response.is_duplicate,
                confidence=response.confidence,
                reasoning=response.reasoning,
                key_factors=response.key_factors,
                react_trace=response.react_trace,
                cached=False,
                processing_time_ms=round((time.time() - start_time) * 1000, 2)
            )

            # Merge if duplicate
            if result.is_duplicate:
                result.merged_record = self._merge_practitioners(
                    practitioner1, practitioner2
                )
                self.stats["duplicates_found"] += 1

            # Cache result
            if self.cache:
                self.cache.set(practitioner1, practitioner2, result)

            # Update stats
            self.stats["total_processing_time_ms"] += result.processing_time_ms

            self.logger.info(
                f"ReAct Decision: {result.is_duplicate} "
                f"(conf: {result.confidence:.2f}, "
                f"time: {result.processing_time_ms}ms)"
            )

            return result

        except Exception as e:
            self.logger.error(f"ReAct deduplication failed: {e}", exc_info=True)

            # Return conservative fallback
            return PractitionerMatch(
                is_duplicate=False,
                confidence=0.0,
                reasoning=f"Error during ReAct analysis: {str(e)}",
                key_factors=["error"],
                react_trace="Error occurred during analysis",
                cached=False
            )

    async def deduplicate_list(
        self,
        practitioners: List[Dict[str, Any]],
        confidence_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Deduplicate a list of practitioners with progress tracking using ReAct
        """
        if confidence_threshold is None:
            confidence_threshold = self.confidence_threshold

        self.logger.info(
            f"Starting ReAct deduplication: {len(practitioners)} practitioners "
            f"(threshold: {confidence_threshold})"
        )

        if len(practitioners) <= 1:
            return practitioners

        merged_indices = set()
        deduplicated = []

        total_comparisons = sum(range(len(practitioners)))
        current_comparison = 0

        for i in range(len(practitioners)):
            if i in merged_indices:
                continue

            current = practitioners[i]

            for j in range(i + 1, len(practitioners)):
                if j in merged_indices:
                    continue

                current_comparison += 1

                # Progress logging
                if current_comparison % 10 == 0:
                    progress = (current_comparison / total_comparisons) * 100
                    self.logger.info(f"ReAct Progress: {progress:.1f}% ({current_comparison}/{total_comparisons})")

                # Compare using ReAct
                match = await self.are_duplicates(current, practitioners[j])

                # Log decision with ReAct trace snippet
                trace_snippet = match.react_trace[:100] + "..." if match.react_trace and len(match.react_trace) > 100 else match.react_trace
                self.logger.debug(
                    f"[{i}] vs [{j}]: {match.is_duplicate} "
                    f"(conf: {match.confidence:.2f}) "
                    f"- Factors: {', '.join(match.key_factors[:3])}"
                    f"\n  Trace: {trace_snippet}"
                )

                # Merge if high confidence
                if match.is_duplicate and match.confidence >= confidence_threshold:
                    self.logger.info(f"✓ ReAct Merging [{i}] and [{j}]")
                    current = match.merged_record
                    merged_indices.add(j)

            deduplicated.append(current)

        self.logger.info(
            f"✓ ReAct Deduplication complete: "
            f"{len(practitioners)} → {len(deduplicated)} practitioners "
            f"({len(merged_indices)} duplicates removed)"
        )

        return deduplicated

    def _merge_practitioners(
        self,
        p1: Dict[str, Any],
        p2: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Intelligently merge two practitioner records"""
        merged = {}

        # Use most complete name
        merged['provider_name'] = self._choose_best_value(
            p1.get('provider_name'),
            p2.get('provider_name'),
            prefer_longer=True
        )

        # Use most complete title
        merged['title_role'] = self._choose_best_value(
            p1.get('title_role'),
            p2.get('title_role'),
            prefer_longer=True
        )

        # Use earliest first appointment
        merged['date_of_first_appointment'] = self._choose_earliest_date(
            p1.get('date_of_first_appointment'),
            p2.get('date_of_first_appointment')
        )

        # Use latest most recent appointment
        merged['date_of_most_recent_appointment'] = self._choose_latest_date(
            p1.get('date_of_most_recent_appointment'),
            p2.get('date_of_most_recent_appointment')
        )

        # Merge page numbers
        pages1 = p1.get('page_numbers', []) or []
        pages2 = p2.get('page_numbers', []) or []
        merged['page_numbers'] = sorted(set(pages1 + pages2))

        # Use most specific consultation type
        if (p1.get('consultation_type') == 'regular_treater' or
            p2.get('consultation_type') == 'regular_treater'):
            merged['consultation_type'] = 'regular_treater'
        else:
            merged['consultation_type'] = (
                p1.get('consultation_type') or p2.get('consultation_type')
            )

        return merged

    def _choose_best_value(
        self,
        val1: Optional[str],
        val2: Optional[str],
        prefer_longer: bool = False
    ) -> Optional[str]:
        """Choose best value between two options"""
        if not val1:
            return val2
        if not val2:
            return val1

        if prefer_longer:
            return val1 if len(val1) >= len(val2) else val2

        return val1

    def _choose_earliest_date(
        self,
        date1: Optional[str],
        date2: Optional[str]
    ) -> Optional[str]:
        """Choose earliest date"""
        if not date1:
            return date2
        if not date2:
            return date1
        return min(date1, date2)

    def _choose_latest_date(
        self,
        date1: Optional[str],
        date2: Optional[str]
    ) -> Optional[str]:
        """Choose latest date"""
        if not date1:
            return date2
        if not date2:
            return date1
        return max(date1, date2)

    def get_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        stats = self.stats.copy()

        # Add cache stats if available
        if self.cache:
            stats["cache"] = self.cache.stats()

        # Calculate averages
        if stats["comparisons"] > 0:
            stats["avg_processing_time_ms"] = round(
                stats["total_processing_time_ms"] / stats["comparisons"], 2
            )
            stats["duplicate_rate"] = f"{(stats['duplicates_found'] / stats['comparisons']) * 100:.1f}%"

        return stats

    def reset_stats(self):
        """Reset statistics"""
        self.stats = {
            "comparisons": 0,
            "duplicates_found": 0,
            "cache_hits": 0,
            "validation_failures": 0,
            "total_processing_time_ms": 0
        }

        if self.cache:
            self.cache.clear()


# ============================================================================
# PROMPT VERSION MANAGEMENT
# ============================================================================

class PromptVersionManager:
    """Manage multiple prompt versions for A/B testing"""

    def __init__(self, prompts_dir: str = "config/prompts"):
        self.prompts_dir = Path(prompts_dir)
        self.prompts_dir.mkdir(parents=True, exist_ok=True)

    def save_prompt_version(self, version: str, prompt: str):
        """Save prompt version to file"""
        file_path = self.prompts_dir / f"dedup_react_v{version}.txt"
        file_path.write_text(prompt, encoding='utf-8')
        logger.info(f"Saved ReAct prompt version {version} to {file_path}")

    def load_prompt_version(self, version: str) -> str:
        """Load specific prompt version"""
        file_path = self.prompts_dir / f"dedup_react_v{version}.txt"
        if not file_path.exists():
            raise FileNotFoundError(f"ReAct prompt version {version} not found")
        return file_path.read_text(encoding='utf-8')

    def list_versions(self) -> List[str]:
        """List all available prompt versions"""
        return [
            f.stem.replace('dedup_react_v', '')
            for f in self.prompts_dir.glob('dedup_react_v*.txt')
        ]