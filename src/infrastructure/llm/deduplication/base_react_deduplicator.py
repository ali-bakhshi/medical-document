# src/infrastructure/llm/deduplication/base_react_deduplicator.py
"""
Base ReAct Deduplicator - Shared infrastructure for all domain-specific deduplicators
Provides: Caching, Validation, Response Parsing, Performance Tracking
"""
import logging
import hashlib
import json
import re
from typing import List, Dict, Any, Optional, Tuple, Generic, TypeVar
from datetime import datetime, timedelta
from abc import ABC, abstractmethod
from pydantic import BaseModel, Field, validator

from ..llm_interface import ILLMService, LLMMessage

logger = logging.getLogger(__name__)

T = TypeVar('T', bound=BaseModel)  # Generic for domain-specific match result


# ============================================================================
# SHARED MODELS
# ============================================================================

class BaseDeduplicationDecision(BaseModel):
    """Base structured output from ReAct"""
    is_duplicate: bool = Field(description="Whether records are duplicates")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score")
    reasoning: str = Field(min_length=10, description="Detailed ReAct analysis")
    key_factors: List[str] = Field(default_factory=list, description="Key decision factors")
    react_trace: Optional[str] = Field(default=None, description="ReAct thought process")

    @validator('confidence')
    def validate_confidence(cls, v):
        return round(v, 2)


class BaseMatchResult(BaseModel):
    """Base result of comparison"""
    is_duplicate: bool
    confidence: float
    reasoning: str
    key_factors: List[str] = Field(default_factory=list)
    react_trace: Optional[str] = None
    merged_record: Optional[Dict[str, Any]] = None
    cached: bool = Field(default=False)
    processing_time_ms: Optional[float] = None


# ============================================================================
# SHARED CACHING LAYER
# ============================================================================

class ComparisonCache:
    """Generic cache for deduplication results"""

    def __init__(self, ttl_hours: int = 24, max_size: int = 1000):
        self._cache: Dict[str, Tuple[Any, datetime]] = {}
        self.ttl = timedelta(hours=ttl_hours)
        self.max_size = max_size
        self.hits = 0
        self.misses = 0

    def _generate_key(self, rec1: Dict[str, Any], rec2: Dict[str, Any], key_fields: List[str]) -> str:
        """Generate cache key from specified fields"""
        values = []
        for field in key_fields:
            val1 = str(rec1.get(field, '')).lower()
            val2 = str(rec2.get(field, '')).lower()
            values.extend(sorted([val1, val2]))  # Order-independent

        key_data = "|".join(values)
        return hashlib.md5(key_data.encode()).hexdigest()

    def get(self, rec1: Dict[str, Any], rec2: Dict[str, Any], key_fields: List[str]) -> Optional[Any]:
        """Get cached result if available and fresh"""
        key = self._generate_key(rec1, rec2, key_fields)

        if key in self._cache:
            result, timestamp = self._cache[key]
            if datetime.now() - timestamp < self.ttl:
                self.hits += 1
                if hasattr(result, 'cached'):
                    result.cached = True
                return result
            else:
                del self._cache[key]

        self.misses += 1
        return None

    def set(self, rec1: Dict[str, Any], rec2: Dict[str, Any], key_fields: List[str], result: Any):
        """Store result in cache"""
        key = self._generate_key(rec1, rec2, key_fields)

        # Evict oldest if at capacity
        if len(self._cache) >= self.max_size:
            oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][1])
            del self._cache[oldest_key]

        self._cache[key] = (result, datetime.now())

    def stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0
        return {
            "size": len(self._cache),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": f"{hit_rate:.1f}%"
        }

    def clear(self):
        self._cache.clear()
        self.hits = 0
        self.misses = 0


# ============================================================================
# SHARED RESPONSE PARSER
# ============================================================================

class ReActResponseParser:
    """Parse ReAct responses into trace and decision"""

    @staticmethod
    def parse_react_response(response: str) -> Tuple[Optional[str], Optional[dict]]:
        """Parse ReAct response into trace and decision JSON"""
        parts = response.split('DECISION:', 1)

        if len(parts) == 2:
            react_trace = parts[0].strip()
            json_part = parts[1].strip()
        else:
            react_trace = response
            json_part = response

        decision_dict = ReActResponseParser._extract_json(json_part)
        return react_trace, decision_dict

    @staticmethod
    def _extract_json(content: str) -> Optional[dict]:
        """Extract JSON from content with markdown or extra text"""
        # Try markdown code blocks
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # Try raw JSON (last occurrence)
        json_matches = list(re.finditer(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', content, re.DOTALL))
        if json_matches:
            for match in reversed(json_matches):
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    continue

        return None


# ============================================================================
# BASE VALIDATOR
# ============================================================================

class BaseResultValidator:
    """Base validation logic for deduplication results"""

    @staticmethod
    def validate_decision(
            decision: BaseDeduplicationDecision,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any],
            domain_validators: Optional[List[callable]] = None
    ) -> Tuple[bool, Optional[str]]:
        """
        Validate decision makes sense
        Returns: (is_valid, error_message)
        """
        # Basic validation
        if len(decision.reasoning) < 20:
            return False, "Reasoning too brief"

        if decision.confidence > 0.7 and not decision.key_factors:
            return False, "High confidence needs key factors"

        # Run domain-specific validators
        if domain_validators:
            for validator in domain_validators:
                is_valid, error = validator(decision, rec1, rec2)
                if not is_valid:
                    return False, error

        return True, None


# ============================================================================
# BASE DEDUPLICATOR (ABSTRACT)
# ============================================================================

class BaseReActDeduplicator(ABC, Generic[T]):
    """
    Abstract base class for domain-specific ReAct deduplicators

    Provides:
    - Caching infrastructure
    - Performance tracking
    - Response parsing
    - Validation framework

    Subclasses must implement:
    - get_system_prompt()
    - get_user_prompt()
    - format_record()
    - merge_records()
    - get_cache_key_fields()
    - validate_domain_specific()
    """

    def __init__(
            self,
            llm_service: ILLMService,
            agent_name: str,
            enable_cache: bool = True,
            cache_ttl_hours: int = 24,
            confidence_threshold: float = 0.7,
            enable_validation: bool = True
    ):
        self.llm_service = llm_service
        self.agent_name = agent_name
        self.confidence_threshold = confidence_threshold
        self.enable_validation = enable_validation
        self.logger = logging.getLogger(f"{__name__}.{agent_name}")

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
            f"Initialized {agent_name} ReAct Deduplicator "
            f"(cache={enable_cache}, validation={enable_validation}, threshold={confidence_threshold})"
        )

    # ========================================================================
    # ABSTRACT METHODS - Must be implemented by subclasses
    # ========================================================================

    @abstractmethod
    def get_system_prompt(self) -> str:
        """Return domain-specific system prompt with ReAct instructions"""
        pass

    @abstractmethod
    def get_user_prompt_template(self) -> str:
        """Return user prompt template with placeholders"""
        pass

    @abstractmethod
    def format_record(self, record: Dict[str, Any]) -> str:
        """Format record for prompt"""
        pass

    @abstractmethod
    def merge_records(self, rec1: Dict[str, Any], rec2: Dict[str, Any]) -> Dict[str, Any]:
        """Intelligently merge two duplicate records"""
        pass

    @abstractmethod
    def get_cache_key_fields(self) -> List[str]:
        """Return fields to use for cache key generation"""
        pass

    @abstractmethod
    def validate_domain_specific(
            self,
            decision: BaseDeduplicationDecision,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any]
    ) -> Tuple[bool, Optional[str]]:
        """Domain-specific validation logic"""
        pass

    # ========================================================================
    # CONCRETE METHODS - Shared implementation
    # ========================================================================

    async def are_duplicates(
            self,
            record1: Dict[str, Any],
            record2: Dict[str, Any]
    ) -> T:
        """Determine if two records are duplicates using ReAct"""
        import time
        start_time = time.time()

        self.stats["comparisons"] += 1

        # Check cache
        if self.cache:
            cached = self.cache.get(record1, record2, self.get_cache_key_fields())
            if cached:
                self.stats["cache_hits"] += 1
                return cached

        try:
            # Format records
            rec1_formatted = self.format_record(record1)
            rec2_formatted = self.format_record(record2)

            # Build messages
            messages = [
                LLMMessage(role="system", content=self.get_system_prompt()),
                LLMMessage(
                    role="user",
                    content=self.get_user_prompt_template().format(
                        rec1_formatted=rec1_formatted,
                        rec2_formatted=rec2_formatted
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
            react_trace, decision_dict = ReActResponseParser.parse_react_response(
                llm_response.content
            )

            if not decision_dict:
                raise ValueError("Could not parse decision from LLM response")

            # Create decision object
            decision = BaseDeduplicationDecision(
                is_duplicate=decision_dict.get('is_duplicate', False),
                confidence=float(decision_dict.get('confidence', 0.5)),
                reasoning=decision_dict.get('reasoning', 'No reasoning'),
                key_factors=decision_dict.get('key_factors', []),
                react_trace=react_trace
            )

            # Validate
            if self.enable_validation:
                is_valid, error = self._validate_decision(decision, record1, record2)
                if not is_valid:
                    self.stats["validation_failures"] += 1
                    result = self._create_fallback_result(record1, record2, error)
                    if self.cache:
                        self.cache.set(record1, record2, self.get_cache_key_fields(), result)
                    return result

            # Create result
            result = self._create_match_result(
                decision, record1, record2,
                processing_time_ms=round((time.time() - start_time) * 1000, 2)
            )

            # Cache
            if self.cache:
                self.cache.set(record1, record2, self.get_cache_key_fields(), result)

            # Update stats
            if result.is_duplicate:
                self.stats["duplicates_found"] += 1
            self.stats["total_processing_time_ms"] += result.processing_time_ms

            self.logger.info(
                f"Decision: {result.is_duplicate} (conf: {result.confidence:.2f}, "
                f"time: {result.processing_time_ms}ms)"
            )

            return result

        except Exception as e:
            self.logger.error(f"Deduplication failed: {e}", exc_info=True)
            return self._create_error_result(str(e))

    async def deduplicate_list(
            self,
            records: List[Dict[str, Any]],
            confidence_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Deduplicate a list of records"""
        if confidence_threshold is None:
            confidence_threshold = self.confidence_threshold

        self.logger.info(
            f"Starting deduplication: {len(records)} records (threshold: {confidence_threshold})"
        )

        if len(records) <= 1:
            return records

        merged_indices = set()
        deduplicated = []

        for i in range(len(records)):
            if i in merged_indices:
                continue

            current = records[i]

            for j in range(i + 1, len(records)):
                if j in merged_indices:
                    continue

                match = await self.are_duplicates(current, records[j])

                if match.is_duplicate and match.confidence >= confidence_threshold:
                    self.logger.info(f"✓ Merging [{i}] and [{j}]")
                    current = match.merged_record
                    merged_indices.add(j)

            deduplicated.append(current)

        self.logger.info(
            f"✓ Deduplication complete: {len(records)} → {len(deduplicated)} records"
        )

        return deduplicated

    def _validate_decision(
            self,
            decision: BaseDeduplicationDecision,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any]
    ) -> Tuple[bool, Optional[str]]:
        """Validate decision using base + domain-specific validators"""
        # Base validation
        is_valid, error = BaseResultValidator.validate_decision(decision, rec1, rec2)
        if not is_valid:
            return False, error

        # Domain-specific validation
        return self.validate_domain_specific(decision, rec1, rec2)

    @abstractmethod
    def _create_match_result(
            self,
            decision: BaseDeduplicationDecision,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any],
            processing_time_ms: float
    ) -> T:
        """Create domain-specific match result"""
        pass

    @abstractmethod
    def _create_fallback_result(
            self,
            rec1: Dict[str, Any],
            rec2: Dict[str, Any],
            error: str
    ) -> T:
        """Create fallback result when validation fails"""
        pass

    @abstractmethod
    def _create_error_result(self, error: str) -> T:
        """Create error result"""
        pass

    def get_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        stats = self.stats.copy()

        if self.cache:
            stats["cache"] = self.cache.stats()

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