"""
Unified Deduplication Service
Handles deduplication for all agents with appropriate strategies

Place in: src/application/services/unified_deduplication_service.py
"""
import logging
from typing import List, Dict, Any, Optional, Callable
from datetime import datetime
from difflib import SequenceMatcher
from collections import Counter

logger = logging.getLogger(__name__)


class UnifiedDeduplicationService:
    """
    Centralized deduplication for all agents

    Strategies:
    - Rule-based: Fast, deterministic (medications, diagnoses, etc.)
    - ReAct: LLM reasoning (practitioners - already implemented)
    - Demographics: Custom smart logic (already implemented)
    """

    def __init__(
            self,
            practitioner_deduplicator=None,
            enable_logging: bool = True
    ):
        self.practitioner_deduplicator = practitioner_deduplicator
        self.logger = logging.getLogger(__name__)
        self.enable_logging = enable_logging

        # Statistics
        self.stats = {
            "total_deduplication_calls": 0,
            "records_before": 0,
            "records_after": 0,
            "duplicates_removed": 0
        }

    # ========================================================================
    # MAIN DEDUPLICATION DISPATCHER
    # ========================================================================

    async def deduplicate_agent_results(
            self,
            agent_name: str,
            results: List[Any]
    ) -> List[Any]:
        """
        Main entry point - routes to appropriate deduplication strategy

        Args:
            agent_name: Name of the agent
            results: List of results to deduplicate

        Returns:
            Deduplicated list
        """
        if not results or len(results) <= 1:
            return results

        self.stats["total_deduplication_calls"] += 1
        self.stats["records_before"] += len(results)

        self.logger.info(f"🔍 Deduplicating {agent_name}: {len(results)} records")
        self.logger.debug(f"   Input type: {type(results)}, First item: {type(results[0]) if results else 'N/A'}")

        # Route to appropriate strategy
        deduplication_strategy = {
            "ClaimantDemographicsAgent": self._deduplicate_demographics,
            "MedicalPractitionerAgent": self._deduplicate_practitioners,
            "DiagnosisAgent": self._deduplicate_diagnosis,
            "MedicationAgent": self._deduplicate_medications,
            "TreatmentAgent": self._deduplicate_treatments,
            "PathologyAgent": self._deduplicate_pathology,
            "FunctionalLimitationsAgent": self._deduplicate_functional_activities,
            "RTWAgent": self._merge_rtw,
            "BPSFactorsAgent": self._deduplicate_bps_factors,
            "MedicalHistoryAgent": self._deduplicate_medical_history,
            "DocumentMetadataAgent": self._keep_all  # Keep all document metadata
        }

        strategy = deduplication_strategy.get(agent_name, self._no_deduplication)
        deduplicated = await strategy(results)

        self.stats["records_after"] += len(deduplicated) if isinstance(deduplicated, list) else 1
        self.stats["duplicates_removed"] += (
                    len(results) - (len(deduplicated) if isinstance(deduplicated, list) else 1))

        removed = len(results) - (len(deduplicated) if isinstance(deduplicated, list) else 1)
        self.logger.info(
            f"✅ {agent_name}: {len(results)} → {len(deduplicated) if isinstance(deduplicated, list) else 1} "
            f"({removed} duplicates removed)"
        )

        return deduplicated

    # ========================================================================
    # DEMOGRAPHICS (Already implemented - keep existing logic)
    # ========================================================================

    async def _deduplicate_demographics(self, results: List[Dict]) -> List[Dict]:
        """Use existing smart demographics deduplication"""
        from ...agents.collation_agent import CollationAgent

        # Use existing CollationAgent logic
        collation_agent = CollationAgent()
        return collation_agent._deduplicate_demographics_smart(results)

    # ========================================================================
    # PRACTITIONERS (Already implemented - use ReAct)
    # ========================================================================

    async def _deduplicate_practitioners(self, results: List[Dict]) -> List[Dict]:
        """Use existing ReAct practitioner deduplication"""
        if not results:
            return []

        self.logger.info(f"Deduplicating {len(results)} practitioners")

        # Use ReAct deduplicator if available
        if self.practitioner_deduplicator:
            self.logger.info("Using ReAct deduplicator for practitioners")
            deduplicated = await self.practitioner_deduplicator.deduplicate_list(results)

            removed = len(results) - len(deduplicated)
            if removed > 0:
                self.logger.info(f"✓ ReAct dedup: {len(results)} → {len(deduplicated)}")

            return deduplicated

        # Fallback: Rule-based deduplication
        self.logger.warning("No ReAct deduplicator available, using fallback")
        return self._deduplicate_practitioners_fallback(results)

    def _deduplicate_practitioners_fallback(self, practitioners: List[Dict]) -> List[Dict]:
        """
        Fallback practitioner deduplication using name normalization

        Better matching for cases like:
        - "Kendra Xiao Tong Xu" vs "Kendra Xu"
        - "Dr. John Smith" vs "John Smith"
        - "Smith, John" vs "John Smith"
        """
        if not practitioners or len(practitioners) <= 1:
            return practitioners

        self.logger.info(f"Fallback dedup for {len(practitioners)} practitioners")

        grouped = {}

        for prac in practitioners:
            name = prac.get('provider_name', '')
            role = prac.get('title_role', '')

            # Normalize name for matching
            normalized_name = self._normalize_practitioner_name(name)
            normalized_role = role.lower().strip()

            # Create key: normalized_name + role
            key = f"{normalized_name}|{normalized_role}"

            if key not in grouped:
                grouped[key] = []
            grouped[key].append(prac)

            self.logger.debug(f"Grouped '{name}' ({role}) → '{key}'")

        # Merge grouped practitioners
        deduplicated = []
        for key, group in grouped.items():
            if len(group) == 1:
                deduplicated.append(group[0])
            else:
                self.logger.info(f"Merging {len(group)} practitioners: {key}")
                merged = self._merge_practitioners_simple(group)
                deduplicated.append(merged)

        return deduplicated

    def _normalize_practitioner_name(self, name: str) -> str:
        """
        Aggressive name normalization for practitioner matching

        Examples:
        - "Kendra Xiao Tong Xu" → "kendraxu"
        - "Kendra Xu" → "kendraxu"
        - "Dr. John Smith" → "johnsmith"
        - "Smith, John" → "johnsmith"
        """
        if not name:
            return ""

        import re

        # Convert to lowercase
        name = name.lower().strip()

        # Remove titles
        titles = ['dr', 'dr.', 'prof', 'prof.', 'mr', 'mr.', 'mrs', 'mrs.', 'ms', 'ms.', 'miss']
        for title in titles:
            name = re.sub(rf'\b{re.escape(title)}\b', '', name)

        # Remove punctuation
        name = re.sub(r'[.,;:\-\'\"()]', ' ', name)

        # Split into words
        words = name.split()

        # For names with 3+ parts, keep first and last
        # "Kendra Xiao Tong Xu" → "kendra xu"
        if len(words) >= 3:
            normalized = f"{words[0]}{words[-1]}"
        elif len(words) == 2:
            normalized = f"{words[0]}{words[1]}"
        else:
            normalized = ''.join(words)

        return normalized

    def _merge_practitioners_simple(self, practitioners: List[Dict]) -> Dict:
        """
        Merge multiple practitioner records

        Strategy:
        - Use longest name (most complete)
        - Use earliest first appointment
        - Use latest most recent appointment
        - Combine all page numbers
        - Prefer "regular_treater" over "one_off"
        """
        if not practitioners:
            return {}

        merged = practitioners[0].copy()

        # Use longest name (most complete)
        names = [p.get('provider_name', '') for p in practitioners if p.get('provider_name')]
        if names:
            merged['provider_name'] = max(names, key=len)

        # Use most complete role
        roles = [p.get('title_role', '') for p in practitioners if p.get('title_role')]
        if roles:
            merged['title_role'] = max(roles, key=len)

        # Use earliest first appointment
        first_appts = [
            p.get('date_of_first_appointment')
            for p in practitioners
            if p.get('date_of_first_appointment') and p.get('date_of_first_appointment') != 'Not stated'
        ]
        if first_appts:
            merged['date_of_first_appointment'] = min(first_appts)

        # Use latest most recent appointment
        recent_appts = [
            p.get('date_of_most_recent_appointment')
            for p in practitioners
            if p.get('date_of_most_recent_appointment') and p.get('date_of_most_recent_appointment') != 'Not stated'
        ]
        if recent_appts:
            merged['date_of_most_recent_appointment'] = max(recent_appts)

        # Combine page numbers
        all_pages = []
        for p in practitioners:
            pages = p.get('page_number', []) or p.get('page_numbers', [])
            if isinstance(pages, list):
                all_pages.extend(pages)
            elif isinstance(pages, int):
                all_pages.append(pages)

        if all_pages:
            merged['page_number'] = sorted(set(all_pages))

        # Prefer regular_treater
        consult_types = [p.get('consultation_type', '') for p in practitioners]
        if 'regular_treater' in consult_types or 'Regular treater' in consult_types:
            merged['consultation_type'] = 'Regular treater'

        self.logger.debug(f"Merged {len(practitioners)} practitioners → {merged['provider_name']}")

        return merged

    # ========================================================================
    # DIAGNOSIS - Rule-based (condition + date)
    # ========================================================================

    async def _deduplicate_diagnosis(self, results: List[Dict]) -> List[Dict]:
        """
        Deduplicate diagnosis records
        Key: condition + diagnosis_date
        """
        if not results or len(results) <= 1:
            return results

        # Extract nested lists
        all_diagnoses = []
        all_symptoms = []
        all_investigations = []
        all_certificates = []
        patient_complaints = []

        for result in results:
            all_diagnoses.extend(result.get('diagnoses', []))
            all_symptoms.extend(result.get('symptoms', []))
            all_investigations.extend(result.get('investigations', []))
            all_certificates.extend(result.get('medical_certificates', []))

            if result.get('patient_complaint'):
                patient_complaints.append(result['patient_complaint'])

        # Deduplicate each type
        dedup_diagnoses = self._deduplicate_by_key(
            all_diagnoses,
            key_fn=lambda d: f"{d.get('condition', '').lower()}|{d.get('diagnosis_date', '')}",
            merge_fn=self._merge_with_page_refs
        )

        dedup_symptoms = self._deduplicate_by_key(
            all_symptoms,
            key_fn=lambda s: f"{s.get('symptom', '').lower()}|{s.get('onset_date', '')}",
            merge_fn=self._merge_with_page_refs
        )

        dedup_investigations = self._deduplicate_by_key(
            all_investigations,
            key_fn=lambda i: f"{i.get('investigation_type', '').lower()}|{i.get('date_performed', '')}",
            merge_fn=self._merge_with_page_refs
        )

        dedup_certificates = self._deduplicate_by_key(
            all_certificates,
            key_fn=lambda c: f"{c.get('certified_off_work_start', '')}|{c.get('certified_off_work_end', '')}",
            merge_fn=self._merge_with_page_refs
        )

        # Merge patient complaints
        merged_complaint = self._merge_patient_complaints(patient_complaints)

        return [{
            'diagnoses': dedup_diagnoses,
            'symptoms': dedup_symptoms,
            'investigations': dedup_investigations,
            'medical_certificates': dedup_certificates,
            'patient_complaint': merged_complaint
        }]

    # ========================================================================
    # MEDICATIONS - Rule-based (medication name)
    # ========================================================================

    async def _deduplicate_medications(self, results: List[Dict]) -> List[Dict]:
        """
        Deduplicate medications by name
        Merge dosage changes from multiple records
        """
        all_meds = []
        for result in results:
            all_meds.extend(result.get('medications', []))

        if not all_meds:
            return [{'medications': []}]

        dedup_meds = self._deduplicate_by_key(
            all_meds,
            key_fn=lambda m: m.get('medication_name', '').lower(),
            merge_fn=self._merge_medications
        )

        return [{'medications': dedup_meds}]

    # ========================================================================
    # TREATMENTS - Rule-based (treatment type + date)
    # ========================================================================

    async def _deduplicate_treatments(self, results: List[Dict]) -> List[Dict]:
        """Deduplicate treatments and rehabilitation info"""
        all_treatments = []
        rehab_infos = []

        for result in results:
            all_treatments.extend(result.get('treatments', []))
            if result.get('rehabilitation'):
                rehab_infos.append(result['rehabilitation'])

        dedup_treatments = self._deduplicate_by_key(
            all_treatments,
            key_fn=lambda t: f"{t.get('treatment_type', '').lower()}|{t.get('start_date', '')}",
            merge_fn=self._merge_with_page_refs
        )

        # Merge rehabilitation info
        merged_rehab = self._merge_rehab_info(rehab_infos)

        return [{
            'treatments': dedup_treatments,
            'rehabilitation': merged_rehab
        }]

    # ========================================================================
    # PATHOLOGY - Rule-based (test name + date)
    # ========================================================================

    async def _deduplicate_pathology(self, results: List[Dict]) -> List[Dict]:
        """Deduplicate pathology results by test + date"""
        all_results = []

        for result in results:
            all_results.extend(result.get('pathology_results', []))

        if not all_results:
            return [{'pathology_results': []}]

        dedup_results = self._deduplicate_by_key(
            all_results,
            key_fn=lambda p: f"{p.get('test_name', '').lower()}|{p.get('test_date', '')}",
            merge_fn=self._merge_with_page_refs
        )

        # Sort by date
        dedup_results.sort(key=lambda x: x.get('test_date', '9999-99-99'))

        return [{'pathology_results': dedup_results}]

    # ========================================================================
    # FUNCTIONAL ACTIVITIES - Rule-based (activity name)
    # ========================================================================

    async def _deduplicate_functional_activities(self, results: List[Dict]) -> List[Dict]:
        """Deduplicate functional activities by name, keep most recent"""
        all_activities = []

        for result in results:
            if isinstance(result, list):
                all_activities.extend(result)
            elif isinstance(result, dict):
                all_activities.extend(result.get('activities', []))

        if not all_activities:
            return []

        dedup_activities = self._deduplicate_by_key(
            all_activities,
            key_fn=lambda a: a.get('activity_name', '').lower(),
            merge_fn=self._merge_activities
        )

        return dedup_activities

    # ========================================================================
    # RTW - Merge (typically single record)
    # ========================================================================

    async def _merge_rtw(self, results: List[Dict]) -> List[Dict]:
        """Merge RTW information (usually single record per claim)"""
        if not results:
            return [{}]

        merged = {
            'certified_periods': [],
            'suitable_duties': {},
            'rtw_prognosis': {},
            'future_capacity': {},
            'graduated_rtw_plan': {}
        }

        for result in results:
            merged['certified_periods'].extend(result.get('certified_periods', []))

            if result.get('suitable_duties'):
                merged['suitable_duties'] = result['suitable_duties']
            if result.get('rtw_prognosis'):
                merged['rtw_prognosis'] = result['rtw_prognosis']
            if result.get('future_capacity'):
                merged['future_capacity'] = result['future_capacity']
            if result.get('graduated_rtw_plan'):
                merged['graduated_rtw_plan'] = result['graduated_rtw_plan']

        return [merged]

    # ========================================================================
    # BPS FACTORS - Rule-based (factor type + category)
    # ========================================================================

    async def _deduplicate_bps_factors(self, results: List[Dict]) -> List[Dict]:
        """Deduplicate BPS factors"""
        all_factors = []
        summaries = []

        for result in results:
            all_factors.extend(result.get('bps_factors', []))
            if result.get('bps_summary'):
                summaries.append(result['bps_summary'])

        dedup_factors = self._deduplicate_by_key(
            all_factors,
            key_fn=lambda f: f"{f.get('factor_category', '')}|{f.get('factor_type', '').lower()}",
            merge_fn=self._merge_bps_factors
        )

        merged_summary = self._merge_bps_summaries(summaries)

        return [{
            'bps_factors': dedup_factors,
            'bps_summary': merged_summary
        }]

    # ========================================================================
    # MEDICAL HISTORY - Rule-based (date + event description)
    # ========================================================================

    async def _deduplicate_medical_history(self, results: List[Dict]) -> List[Dict]:
        """Deduplicate medical history timeline"""
        all_events = []
        all_family_history = []
        summaries = []

        for result in results:
            all_events.extend(result.get('medical_history_timeline', []))
            all_family_history.extend(result.get('family_medical_history', []))
            if result.get('chronology_summary'):
                summaries.append(result['chronology_summary'])

        # Deduplicate events
        dedup_events = self._deduplicate_by_key(
            all_events,
            key_fn=lambda e: f"{e.get('event_date', '')}|{e.get('event_description', '').lower()[:50]}",
            merge_fn=self._merge_with_page_refs
        )

        # Sort chronologically
        dedup_events.sort(key=lambda x: x.get('event_date', '9999-99-99'))

        # Deduplicate family history
        dedup_family = self._deduplicate_by_key(
            all_family_history,
            key_fn=lambda f: f"{f.get('relationship', '')}|{f.get('condition', '').lower()}",
            merge_fn=self._merge_with_page_refs
        )

        # Create summary
        merged_summary = {
            'earliest_event_date': dedup_events[0].get('event_date') if dedup_events else None,
            'most_recent_event_date': dedup_events[-1].get('event_date') if dedup_events else None,
            'total_events': len(dedup_events),
            'sentinel_events': [e['event_description'] for e in dedup_events if e.get('significance') == 'major'],
            'gaps_in_history': []
        }

        return [{
            'medical_history_timeline': dedup_events,
            'family_medical_history': dedup_family,
            'chronology_summary': merged_summary
        }]

    # ========================================================================
    # HELPER METHODS
    # ========================================================================

    def _deduplicate_by_key(
            self,
            items: List[Dict],
            key_fn: Callable[[Dict], str],
            merge_fn: Callable[[List[Dict]], Dict]
    ) -> List[Dict]:
        """
        Generic deduplication by key function

        Args:
            items: List of items to deduplicate
            key_fn: Function to extract key from item
            merge_fn: Function to merge duplicate items

        Returns:
            Deduplicated list
        """
        if not items:
            return []

        grouped = {}
        for item in items:
            key = key_fn(item)
            if key not in grouped:
                grouped[key] = []
            grouped[key].append(item)

        deduplicated = []
        for key, group in grouped.items():
            if len(group) == 1:
                deduplicated.append(group[0])
            else:
                merged = merge_fn(group)
                deduplicated.append(merged)

        return deduplicated

    def _merge_with_page_refs(self, items: List[Dict]) -> Dict:
        """Merge items by combining page references"""
        if not items:
            return {}

        merged = items[0].copy()
        all_pages = []

        for item in items:
            pages = item.get('page_numbers', []) or []
            all_pages.extend(pages)

        merged['page_numbers'] = sorted(set(all_pages))
        return merged

    def _merge_medications(self, meds: List[Dict]) -> Dict:
        """Merge medication records"""
        if not meds:
            return {}

        merged = meds[0].copy()

        # Combine dosage changes
        all_changes = []
        for med in meds:
            all_changes.extend(med.get('dosage_changes', []))
        merged['dosage_changes'] = all_changes

        # Use most recent dates
        dates = [m.get('last_prescribed_date') for m in meds if m.get('last_prescribed_date')]
        if dates:
            merged['last_prescribed_date'] = max(dates)

        # Combine page numbers
        all_pages = []
        for med in meds:
            all_pages.extend(med.get('page_numbers', []))
        merged['page_numbers'] = sorted(set(all_pages))

        return merged

    def _merge_activities(self, activities: List[Dict]) -> Dict:
        """Merge functional activity records - prefer most recent"""
        if not activities:
            return {}

        # Sort by date (most recent first)
        sorted_acts = sorted(
            activities,
            key=lambda a: a.get('date') or '0000-00-00',
            reverse=True
        )

        merged = sorted_acts[0].copy()

        # Combine page numbers
        all_pages = []
        for act in activities:
            all_pages.extend(act.get('page_number', []))
        merged['page_number'] = sorted(set(all_pages))

        return merged

    def _merge_bps_factors(self, factors: List[Dict]) -> Dict:
        """Merge BPS factor records"""
        if not factors:
            return {}

        merged = factors[0].copy()

        # Combine changes over time
        all_changes = []
        for factor in factors:
            all_changes.extend(factor.get('changes_over_time', []))
        merged['changes_over_time'] = all_changes

        # Combine page numbers
        all_pages = []
        for factor in factors:
            all_pages.extend(factor.get('page_numbers', []))
        merged['page_numbers'] = sorted(set(all_pages))

        return merged

    def _merge_patient_complaints(self, complaints: List[Dict]) -> Dict:
        """Merge patient complaint records"""
        if not complaints:
            return {}

        # Use most complete record
        return max(complaints, key=lambda c: sum(1 for v in c.values() if v))

    def _merge_rehab_info(self, rehab_infos: List[Dict]) -> Dict:
        """Merge rehabilitation info"""
        if not rehab_infos:
            return {}

        merged = {}
        for info in rehab_infos:
            for key, value in info.items():
                if value and not merged.get(key):
                    merged[key] = value

        return merged

    def _merge_bps_summaries(self, summaries: List[Dict]) -> Dict:
        """Merge BPS summaries"""
        if not summaries:
            return {}

        all_barriers = []
        all_facilitators = []

        for summary in summaries:
            all_barriers.extend(summary.get('main_barriers', []))
            all_facilitators.extend(summary.get('main_facilitators', []))

        return {
            'main_barriers': list(set(all_barriers)),
            'main_facilitators': list(set(all_facilitators)),
            'overall_impact_assessment': summaries[0].get('overall_impact_assessment') if summaries else None,
            'recommendations': summaries[0].get('recommendations') if summaries else None
        }

    def _merge_practitioners_simple(self, practitioners: List[Dict]) -> Dict:
        """Simple practitioner merge (fallback)"""
        if not practitioners:
            return {}

        merged = practitioners[0].copy()

        # Use earliest first appointment
        first_appts = [p.get('date_of_first_appointment') for p in practitioners if p.get('date_of_first_appointment')]
        if first_appts:
            merged['date_of_first_appointment'] = min(first_appts)

        # Use latest most recent appointment
        recent_appts = [p.get('date_of_most_recent_appointment') for p in practitioners if
                        p.get('date_of_most_recent_appointment')]
        if recent_appts:
            merged['date_of_most_recent_appointment'] = max(recent_appts)

        # Combine page numbers
        all_pages = []
        for p in practitioners:
            all_pages.extend(p.get('page_number', []))
        merged['page_number'] = sorted(set(all_pages))

        return merged

    def _normalize_name(self, name: str) -> str:
        """Normalize name for comparison"""
        if not name:
            return ""

        name = name.lower().strip()

        # Remove titles
        titles = ['dr', 'dr.', 'mr', 'mr.', 'mrs', 'mrs.', 'ms', 'ms.']
        for title in titles:
            if name.startswith(title + ' '):
                name = name[len(title):].strip()

        # Remove punctuation
        import string
        name = name.translate(str.maketrans('', '', string.punctuation))

        return ' '.join(name.split())

    async def _keep_first(self, results: List[Dict]) -> List[Dict]:
        """Keep only first record"""
        return results[:1] if results else []

    async def _no_deduplication(self, results: List[Any]) -> List[Any]:
        """No deduplication - return as is"""
        return results

    def get_stats(self) -> Dict[str, Any]:
        """Get deduplication statistics"""
        return {
            **self.stats,
            "efficiency": f"{(self.stats['duplicates_removed'] / max(self.stats['records_before'], 1)) * 100:.1f}%"
        }

    def reset_stats(self):
        """Reset statistics"""
        self.stats = {
            "total_deduplication_calls": 0,
            "records_before": 0,
            "records_after": 0,
            "duplicates_removed": 0
        }

    async def _keep_all(self, results: List[Dict]) -> List[Dict]:
        """Keep all records (for document metadata)"""
        return results