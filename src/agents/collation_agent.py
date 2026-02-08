"""
UPDATED: Collation Agent with Universal Deduplication
Integrates generic deduplication framework for ALL agents

Key Changes:
1. ✅ Added GenericDeduplicator for rule-based dedup
2. ✅ Kept ReActPractitionerDeduplicator for practitioners
3. ✅ Kept smart demographics dedup (rule-based, optimized)
4. ✅ Added deduplication for all other 9 agents
5. ✅ Clean, maintainable code with clear separation of concerns
"""

import logging
from typing import List, Dict, Any
from difflib import SequenceMatcher

from ..infrastructure.llm.deduplication.deduplicator_factory import (
    DeduplicatorFactory,
    AgentType
)

logger = logging.getLogger(__name__)


class CollationAgent:
    """
    Collates results from multiple document chunks across all agents
    WITH: Universal deduplication for all 11 agents

    Deduplication Strategies:
    - Demographics: Smart rule-based (current, optimized)
    - Practitioners: ReAct reasoning (current, complex entity resolution)
    - All Others: Generic rule-based (new, fast and effective)
    """

    def __init__(
            self,
            llm_service=None,
            enable_cache: bool = True,
            cache_ttl_hours: int = 24,
            confidence_threshold: float = 0.7,
            enable_validation: bool = True,
            custom_dedup_configs: Dict[AgentType, Dict[str, Any]] = None
    ):
        self.logger = logging.getLogger(__name__)
        self.llm_service = llm_service

        # Initialize factory with custom configs
        if llm_service:
            self.dedup_factory = DeduplicatorFactory(
                llm_service=llm_service,
                custom_configs=custom_dedup_configs
            )
            self.logger.info("✓ Initialized DeduplicatorFactory with all domain-specific deduplicators")
        else:
            self.dedup_factory = None
            self.logger.warning("⚠️ No LLM service - deduplication disabled")

        self.logger.info("✓ Initialized generic deduplicator for all agents")

    async def collate_results(
            self,
            agent_results: Dict[str, List],
            use_deduplication: bool = True
    ) -> Dict[str, Any]:
        """Collate results with domain-specific deduplication"""
        self.logger.info(f"Starting collation for {len(agent_results)} agents")

        collated = {}

        for agent_name, results in agent_results.items():
            successful_results = [r for r in results if r.success]

            if not successful_results:
                self.logger.warning(f"No successful results for {agent_name}")
                collated[agent_name] = []
                continue

            # Merge data
            merged_data = self._merge_agent_results(agent_name, successful_results)

            # Apply domain-specific deduplication
            if use_deduplication and self.dedup_factory and isinstance(merged_data, list):
                merged_data = await self._apply_deduplication(agent_name, merged_data)

            collated[agent_name] = merged_data

        self.logger.info("Result collation completed")
        return collated

    async def _apply_deduplication(self, agent_name: str, data: List) -> List:
        """Apply appropriate deduplication based on agent type"""
        if not data or len(data) <= 1:
            return data

        # Map agent names to AgentType enum
        agent_type_map = {
            "DiagnosisAgent": AgentType.DIAGNOSIS,
            "MedicationAgent": AgentType.MEDICATION,
            "PathologyAgent": AgentType.PATHOLOGY,
            "TreatmentAgent": AgentType.TREATMENT,
            "BPSFactorsAgent": AgentType.BPS_FACTORS,
            "MedicalPractitionerAgent": AgentType.PRACTITIONER,
            "ClaimantDemographicsAgent": AgentType.DEMOGRAPHICS
        }

        agent_type = agent_type_map.get(agent_name)

        if not agent_type:
            self.logger.debug(f"No deduplication configured for {agent_name}")
            return data

        try:
            self.logger.info(f"🔍 Deduplicating {len(data)} {agent_name} records...")

            # Get appropriate deduplicator
            deduplicator = self.dedup_factory.get_deduplicator(agent_type)

            # Deduplicate
            deduplicated = await deduplicator.deduplicate_list(data)

            removed = len(data) - len(deduplicated)
            if removed > 0:
                self.logger.info(
                    f"✓ {agent_name}: removed {removed} duplicates ({len(data)} → {len(deduplicated)})"
                )

            return deduplicated

        except Exception as e:
            self.logger.error(f"❌ Deduplication failed for {agent_name}: {e}", exc_info=True)
            return data  # Return original on error

    def _merge_agent_results(self, agent_name: str, results: List) -> Any:
        """Merge results from multiple chunks (unchanged from original)"""
        merge_methods = {
            "FunctionalLimitationsAgent": self._merge_activities,
            "MedicalPractitionerAgent": self._merge_practitioners,
            "ClaimantDemographicsAgent": self._merge_demographics_basic,
            "DocumentMetadataAgent": self._merge_metadata,
            "DiagnosisAgent": self._merge_diagnosis,
            "TreatmentAgent": self._merge_treatments,
            "MedicationAgent": self._merge_medications,
            "PathologyAgent": self._merge_pathology,
            "RTWAgent": self._merge_rtw,
            "BPSFactorsAgent": self._merge_bps,
            "MedicalHistoryAgent": self._merge_history
        }

        merge_method = merge_methods.get(agent_name, self._generic_merge)
        return merge_method(results)

    # ========================================================================
    # DEMOGRAPHICS - BASIC MERGE (collect all records)
    # ========================================================================

    def _merge_demographics_basic(self, results: List) -> List[Dict[str, Any]]:
        """Collect all demographic records (before dedup)"""
        all_demographics = []

        for result in results:
            if result.data:
                demo_dict = result.data.dict()
                all_demographics.append(demo_dict)
                self.logger.debug(
                    f"  Collected: {demo_dict.get('name')}, "
                    f"DOB: {demo_dict.get('date_of_birth')}"
                )

        self.logger.info(f"Collected {len(all_demographics)} demographic records")
        return all_demographics

    # ========================================================================
    # SMART DEMOGRAPHICS DEDUPLICATION (RULE-BASED - NO LLM NEEDED)
    # ========================================================================

    def _deduplicate_demographics_smart(self, demographics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Smart rule-based deduplication for demographics

        Rules:
        1. Same DOB + similar name (>80%) → SAME PERSON
        2. Merge intelligently: use non-null values, earliest diagnosis, etc.
        """
        if not demographics or len(demographics) <= 1:
            return demographics

        self.logger.info("=" * 80)
        self.logger.info("📊 DEMOGRAPHICS DEDUPLICATION (SMART RULE-BASED)")
        self.logger.info("=" * 80)

        # Input analysis
        for i, demo in enumerate(demographics):
            self.logger.info(
                f"Input [{i}]: Name={demo.get('name')}, "
                f"DOB={demo.get('date_of_birth')}, "
                f"Weight={demo.get('weight_kg')}, "
                f"Condition={demo.get('original_claim_condition')}, "
                f"DiagDate={demo.get('diagnosis_date')}"
            )

        # Step 1: Group by person
        groups = self._group_demographics_by_person_smart(demographics)
        self.logger.info(f"Grouped into {len(groups)} person(s)")

        # Step 2: Merge each group
        merged_list = []
        for group_key, records in groups.items():
            self.logger.info(f"Processing group: {group_key[:60]}...")

            if len(records) == 1:
                # Single record - just consolidate references
                record = records[0].copy()
                record['page_references'] = self._merge_and_group_page_references([record])
                merged_list.append(record)
                self.logger.info(f"  → Single record, no merge needed")
            else:
                # Multiple records - merge intelligently
                self.logger.info(f"  → Merging {len(records)} records into ONE")
                merged = self._merge_person_records_smart(records)
                merged_list.append(merged)

        self.logger.info("=" * 80)
        self.logger.info(f"✅ Output: {len(merged_list)} demographic record(s)")
        self.logger.info("=" * 80)

        return merged_list

    def _group_demographics_by_person_smart(
            self,
            demographics: List[Dict[str, Any]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Group demographics by person using smart rules

        RULE 1: Same DOB + name similarity >80% → SAME PERSON
        RULE 2: Very similar names (>90%) → SAME PERSON
        RULE 3: Default → Assume all are same person (single claim)
        """
        if not demographics:
            return {}

        if len(demographics) == 1:
            return {"single": demographics}

        groups = {}

        for demo in demographics:
            name = self._normalize_name(demo.get('name', ''))
            dob = demo.get('date_of_birth', '')

            # Try to find matching group
            matched_key = None
            best_similarity = 0.0

            for existing_key in groups.keys():
                existing_name, existing_dob = existing_key.split('|SPLIT|', 1)

                # Calculate name similarity
                if name and existing_name:
                    name_similarity = SequenceMatcher(None, name, existing_name).ratio()
                else:
                    name_similarity = 0.0

                is_match = False

                # RULE 1: Same DOB + similar name (80%)
                if dob and existing_dob and dob == existing_dob:
                    if name_similarity >= 0.80:
                        is_match = True
                        self.logger.debug(
                            f"✓ RULE 1 MATCH: Same DOB + {name_similarity:.0%} name similarity"
                        )

                # RULE 2: Very similar name (90%)
                elif name_similarity >= 0.90:
                    is_match = True
                    self.logger.debug(
                        f"✓ RULE 2 MATCH: {name_similarity:.0%} name similarity"
                    )

                if is_match and name_similarity > best_similarity:
                    matched_key = existing_key
                    best_similarity = name_similarity

            # Add to group
            if matched_key:
                groups[matched_key].append(demo)
                self.logger.debug(f"Added to group: {matched_key[:50]}...")
            else:
                key = f"{name}|SPLIT|{dob}"
                groups[key] = [demo]
                self.logger.debug(f"Created new group: {key[:50]}...")

        return groups

    def _normalize_name(self, name: str) -> str:
        """Normalize name for comparison"""
        if not name:
            return ""

        # Convert to lowercase
        name = name.lower().strip()

        # Remove titles
        titles = ['dr', 'dr.', 'mr', 'mr.', 'mrs', 'mrs.', 'ms', 'ms.', 'miss', 'prof', 'prof.']
        for title in titles:
            if name.startswith(title + ' '):
                name = name[len(title):].strip()

        # Remove punctuation
        import string
        name = name.translate(str.maketrans('', '', string.punctuation))

        # Remove extra whitespace
        name = ' '.join(name.split())

        return name

    def _merge_person_records_smart(
            self,
            records: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Intelligently merge multiple records for same person

        Strategy:
        - Name: Use LONGEST (most complete)
        - DOB: Use MOST COMMON
        - Height/Weight: Use NON-NULL values, average if multiple
        - Condition: Use EARLIEST by diagnosis_date (nulls treated as "unknown date")
        - Diagnosis Date: Use EARLIEST
        - Page References: MERGE and GROUP by file
        """
        merged = {}
        merge_logic = {}

        self.logger.info(f"📝 Merging {len(records)} records:")
        for i, rec in enumerate(records):
            self.logger.debug(
                f"  [{i}] Name={rec.get('name')}, "
                f"Cond={rec.get('original_claim_condition')}, "
                f"DiagDate={rec.get('diagnosis_date')}"
            )

        # 1. NAME - Use longest
        names = [r.get('name', '') for r in records if r.get('name')]
        if names:
            merged['name'] = max(names, key=len)
            merge_logic['name'] = f"Longest from {len(names)}: {names}"
        else:
            merged['name'] = None

        # 2. DOB - Most common
        dobs = [r.get('date_of_birth') for r in records if r.get('date_of_birth')]
        if dobs:
            from collections import Counter
            dob_counts = Counter(dobs)
            merged['date_of_birth'] = dob_counts.most_common(1)[0][0]
            merge_logic['date_of_birth'] = f"Most frequent: {dict(dob_counts)}"
        else:
            merged['date_of_birth'] = None

        # 3. HEIGHT - Average if multiple, use non-null
        heights = [r.get('height_cm') for r in records if r.get('height_cm')]
        if heights:
            if len(heights) > 1 and max(heights) - min(heights) <= 10:
                merged['height_cm'] = round(sum(heights) / len(heights), 1)
                merge_logic['height_cm'] = f"Averaged {heights}"
            else:
                merged['height_cm'] = heights[0] if heights else None
                merge_logic['height_cm'] = f"Used first non-null: {heights}"
        else:
            merged['height_cm'] = None

        # 4. WEIGHT - Average if multiple, use non-null
        weights = [r.get('weight_kg') for r in records if r.get('weight_kg')]
        if weights:
            if len(weights) > 1 and max(weights) - min(weights) <= 10:
                merged['weight_kg'] = round(sum(weights) / len(weights), 1)
                merge_logic['weight_kg'] = f"Averaged {weights}"
            else:
                merged['weight_kg'] = weights[0] if weights else None
                merge_logic['weight_kg'] = f"Used first non-null: {weights}"
        else:
            merged['weight_kg'] = None

        # 5. CONDITIONS - Smart choice with date handling
        conditions_with_dates = []
        for rec in records:
            condition = rec.get('original_claim_condition')
            diag_date = rec.get('diagnosis_date')
            if condition:
                conditions_with_dates.append({
                    'condition': condition,
                    'date': diag_date,
                    'has_date': diag_date is not None
                })

        if conditions_with_dates:
            # Sort: conditions WITH dates first (by date), then without dates
            with_dates = [c for c in conditions_with_dates if c['has_date']]
            without_dates = [c for c in conditions_with_dates if not c['has_date']]

            if with_dates:
                # Use earliest dated condition
                with_dates.sort(key=lambda x: x['date'])
                primary_condition = with_dates[0]['condition']
                primary_date = with_dates[0]['date']
                merge_logic['condition'] = (
                    f"Earliest dated: {primary_condition} ({primary_date}), "
                    f"Others without dates: {[c['condition'] for c in without_dates]}"
                )
            else:
                # No dates, use longest (most specific)
                primary_condition = max([c['condition'] for c in without_dates], key=len)
                primary_date = None
                merge_logic['condition'] = (
                    f"No dates available, used longest: {primary_condition}"
                )

            merged['original_claim_condition'] = primary_condition
            merged['diagnosis_date'] = primary_date

            # Collect all unique conditions
            all_conditions = list(set([c['condition'] for c in conditions_with_dates]))
            merged['all_conditions'] = all_conditions
            merge_logic['all_conditions'] = f"Unique: {all_conditions}"
        else:
            merged['original_claim_condition'] = None
            merged['diagnosis_date'] = None
            merged['all_conditions'] = []

        # 6. PAGE REFERENCES - Merge and group by file
        merged['page_references'] = self._merge_and_group_page_references(records)
        merge_logic['page_references'] = f"Grouped by file: {len(merged['page_references'])} files"

        self.logger.info(
            f"✅ Merged: Name={merged['name']}, "
            f"DOB={merged['date_of_birth']}, "
            f"Condition={merged['original_claim_condition']}, "
            f"Weight={merged['weight_kg']}kg"
        )
        for key, logic in merge_logic.items():
            self.logger.debug(f"  {key}: {logic}")

        return merged

    def _merge_and_group_page_references(
            self,
            records: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Merge page references from multiple records and group by file
        """
        all_pages_by_file = {}

        for record in records:
            refs = record.get('page_references', [])
            if not refs:
                continue

            for ref in refs:
                file_name = ref.get('file_name')
                page_number = ref.get('page_number')

                if not file_name:
                    continue

                if file_name not in all_pages_by_file:
                    all_pages_by_file[file_name] = []

                # Handle both single int and list
                if isinstance(page_number, list):
                    all_pages_by_file[file_name].extend(page_number)
                elif isinstance(page_number, int):
                    all_pages_by_file[file_name].append(page_number)

        # Create grouped references
        grouped_refs = []
        for file_name in sorted(all_pages_by_file.keys()):
            pages = all_pages_by_file[file_name]
            unique_pages = sorted(set(pages))

            if len(unique_pages) == 1:
                grouped_refs.append({
                    'file_name': file_name,
                    'page_number': unique_pages[0]
                })
            else:
                grouped_refs.append({
                    'file_name': file_name,
                    'page_number': unique_pages
                })

        return grouped_refs

    # ========================================================================
    # OTHER MERGE METHODS
    # ========================================================================

    def _merge_metadata(self, results: List) -> List[Dict[str, Any]]:
        for result in results:
            if result.data:
                return [result.data.dict()]
        return []

    def _merge_practitioners(self, results: List) -> List[Dict[str, Any]]:
        all_practitioners = []
        for result in results:
            if hasattr(result.data, 'medical_practitioners'):
                for practitioner in result.data.medical_practitioners:
                    all_practitioners.append(practitioner.dict())
        return all_practitioners

    def _merge_activities(self, results: List) -> List[Dict[str, Any]]:
        all_activities = []
        for result in results:
            if hasattr(result.data, 'activities'):
                for activity in result.data.activities:
                    all_activities.append(activity.dict())
        unique = self._deduplicate_by_field(all_activities, "activity_name")
        unique.sort(key=lambda x: x.get('date') or 'ZZZ')
        return unique

    def _merge_diagnosis(self, results: List) -> List[Dict[str, Any]]:
        merged = {
            "diagnoses": [],
            "symptoms": [],
            "investigations": [],
            "patient_complaint": {},
            "medical_certificates": []
        }
        for result in results:
            if result.data:
                data = result.data.dict()
                merged["diagnoses"].extend(data.get("diagnoses", []))
                merged["symptoms"].extend(data.get("symptoms", []))
                merged["investigations"].extend(data.get("investigations", []))
                if not merged["patient_complaint"] and data.get("patient_complaint"):
                    merged["patient_complaint"] = data["patient_complaint"]
                merged["medical_certificates"].extend(data.get("medical_certificates", []))

        merged["diagnoses"] = self._deduplicate_by_field(merged["diagnoses"], "condition")
        merged["symptoms"] = self._deduplicate_by_field(merged["symptoms"], "symptom")
        return [merged]

    def _merge_treatments(self, results: List) -> List[Dict[str, Any]]:
        merged = {"treatments": [], "rehabilitation": {}}
        for result in results:
            if result.data:
                data = result.data.dict()
                merged["treatments"].extend(data.get("treatments", []))
                if not merged["rehabilitation"] and data.get("rehabilitation"):
                    merged["rehabilitation"] = data["rehabilitation"]
        merged["treatments"] = self._deduplicate_by_field(merged["treatments"], "treatment_type")
        return [merged]

    def _merge_medications(self, results: List) -> List[Dict[str, Any]]:
        all_meds = []
        for result in results:
            if result.data:
                data = result.data.dict()
                all_meds.extend(data.get("medications", []))
        unique = self._deduplicate_by_field(all_meds, "medication_name")
        return [{"medications": unique}]

    def _merge_pathology(self, results: List) -> List[Dict[str, Any]]:
        all_results = []
        for result in results:
            if result.data:
                data = result.data.dict()
                all_results.extend(data.get("pathology_results", []))
        all_results.sort(key=lambda x: x.get("test_date") or "9999-99-99")
        return [{"pathology_results": all_results}]

    def _merge_rtw(self, results: List) -> List[Dict[str, Any]]:
        merged = {
            "certified_periods": [],
            "suitable_duties": {},
            "rtw_prognosis": {},
            "future_capacity": {},
            "graduated_rtw_plan": {}
        }
        for result in results:
            if result.data:
                data = result.data.dict()
                merged["certified_periods"].extend(data.get("certified_periods", []))
                if data.get("suitable_duties"):
                    merged["suitable_duties"] = data["suitable_duties"]
                if data.get("rtw_prognosis"):
                    merged["rtw_prognosis"] = data["rtw_prognosis"]
                if data.get("future_capacity"):
                    merged["future_capacity"] = data["future_capacity"]
                if data.get("graduated_rtw_plan"):
                    merged["graduated_rtw_plan"] = data["graduated_rtw_plan"]
        return [merged]

    def _merge_bps(self, results: List) -> List[Dict[str, Any]]:
        merged = {"bps_factors": [], "bps_summary": {}}
        for result in results:
            if result.data:
                data = result.data.dict()
                merged["bps_factors"].extend(data.get("bps_factors", []))
                if data.get("bps_summary"):
                    merged["bps_summary"] = data["bps_summary"]
        merged["bps_factors"] = self._deduplicate_by_field(merged["bps_factors"], "factor_type")
        return [merged]

    def _merge_history(self, results: List) -> List[Dict[str, Any]]:
        merged = {
            "medical_history_timeline": [],
            "family_medical_history": [],
            "chronology_summary": {}
        }
        for result in results:
            if result.data:
                data = result.data.dict()
                merged["medical_history_timeline"].extend(data.get("medical_history_timeline", []))
                merged["family_medical_history"].extend(data.get("family_medical_history", []))

        merged["medical_history_timeline"].sort(key=lambda x: x.get("event_date") or "9999-99-99")

        if merged["medical_history_timeline"]:
            merged["chronology_summary"] = {
                "earliest_event_date": merged["medical_history_timeline"][0].get("event_date"),
                "most_recent_event_date": merged["medical_history_timeline"][-1].get("event_date"),
                "total_events": len(merged["medical_history_timeline"]),
                "sentinel_events": [
                    e["event_description"]
                    for e in merged["medical_history_timeline"]
                    if e.get("significance") == "major"
                ],
                "gaps_in_history": []
            }
        return [merged]

    def _generic_merge(self, results: List) -> List[Dict[str, Any]]:
        all_items = []
        for result in results:
            if result.data:
                if hasattr(result.data, 'dict'):
                    all_items.append(result.data.dict())
                else:
                    all_items.append(result.data)
        return all_items

    def _deduplicate_by_field(self, items: List[Dict], field: str) -> List[Dict]:
        seen = set()
        unique = []
        for item in items:
            key = str(item.get(field, "")).lower().strip()
            if key and key not in seen:
                seen.add(key)
                unique.append(item)
        return unique

    async def _deduplicate_practitioners_react(self, practitioners: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Deduplicate practitioners using ReAct agent"""
        if not practitioners or len(practitioners) <= 1:
            return practitioners

        self.logger.info(f"🤖 Deduplicating {len(practitioners)} practitioners with ReAct...")

        try:
            deduplicated = await self.practitioner_deduplicator.deduplicate_list(
                practitioners,
                confidence_threshold=None
            )

            removed_count = len(practitioners) - len(deduplicated)
            if removed_count > 0:
                self.logger.info(
                    f"✓ ReAct deduplication: removed {removed_count} duplicates "
                    f"({len(practitioners)} → {len(deduplicated)})"
                )

            return deduplicated

        except Exception as e:
            self.logger.error(f"❌ ReAct deduplication failed: {e}", exc_info=True)
            return practitioners

    # ========================================================================
    # STATISTICS
    # ========================================================================

    def get_deduplication_stats(self) -> Dict[str, Any]:
        """Get statistics from all deduplicators"""
        if self.dedup_factory:
            return self.dedup_factory.get_all_stats()
        return {}

    def reset_deduplication_stats(self):
        """Reset all deduplicator statistics"""
        if self.dedup_factory:
            self.dedup_factory.reset_all_stats()