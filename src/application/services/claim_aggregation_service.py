"""
WORKING FIX: Update src/application/services/claim_aggregation_service.py

THIS IS WHERE THE DEDUPLICATION MUST HAPPEN!
(After all documents are aggregated)

Replace your entire claim_aggregation_service.py with this file.
"""

import logging
import json
from typing import List, Dict, Any
from datetime import datetime
from difflib import SequenceMatcher
from collections import Counter

logger = logging.getLogger(__name__)


class ClaimAggregationService:
    """Aggregates extraction results from multiple documents with deduplication"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    async def aggregate_claim_documents(
            self,
            extraction_results: List[Dict[str, Any]],
            claim_id: str
    ) -> Dict[str, Any]:
        """
        Merge extractions from multiple documents WITH deduplication

        This is the KEY method where deduplication must happen!
        """

        aggregated = {
            "claim_id": claim_id,
            "aggregation_date": datetime.utcnow().isoformat(),
            "documents_processed": [],
            "merged_results": {}
        }

        # Agent names to process
        agent_names = [
            "DocumentMetadataAgent",
            "ClaimantDemographicsAgent",
            "MedicalPractitionerAgent",
            "DiagnosisAgent",
            "TreatmentAgent",
            "MedicationAgent",
            "PathologyAgent",
            "FunctionalLimitationsAgent",
            "RTWAgent",
            "BPSFactorsAgent",
            "MedicalHistoryAgent"
        ]

        for agent in agent_names:
            aggregated["merged_results"][agent] = []

        # Process each document
        for extraction in extraction_results:
            aggregated["documents_processed"].append({
                "file_name": extraction.get("file_name"),
                "extraction_date": extraction.get("extraction_date")
            })

            results = extraction.get("results", {})
            for agent_name in agent_names:
                if agent_name in results:
                    agent_data = results[agent_name]
                    merged = self._merge_agent_results(
                        agent_name,
                        aggregated["merged_results"][agent_name],
                        agent_data
                    )
                    aggregated["merged_results"][agent_name] = merged

        self.logger.info(
            f"✓ Aggregated {len(extraction_results)} documents for claim {claim_id}"
        )

        # ✅ KEY: DEDUPLICATE DEMOGRAPHICS AFTER AGGREGATION
        self.logger.info("🔍 POST-AGGREGATION DEDUPLICATION")
        aggregated["merged_results"]["ClaimantDemographicsAgent"] = (
            self._deduplicate_demographics(
                aggregated["merged_results"]["ClaimantDemographicsAgent"]
            )
        )

        return aggregated

    def _merge_agent_results(
            self,
            agent_name: str,
            existing: List,
            new_data: Any
    ) -> List:
        """Merge results intelligently"""

        if isinstance(new_data, list):
            # Deduplicate based on key fields
            for item in new_data:
                if item not in existing:
                    existing.append(item)
        elif isinstance(new_data, dict):
            # For dicts, merge if not duplicate
            if new_data not in existing:
                existing.append(new_data)

        return existing

    # ========================================================================
    # DEMOGRAPHICS DEDUPLICATION (THE FIX!)
    # ========================================================================

    def _deduplicate_demographics(self, demographics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Smart deduplication for claimant demographics

        Groups records by person, then merges intelligently
        """
        if not demographics or len(demographics) <= 1:
            return demographics

        self.logger.info("=" * 80)
        self.logger.info("📊 DEMOGRAPHICS DEDUPLICATION")
        self.logger.info("=" * 80)

        for i, demo in enumerate(demographics):
            self.logger.info(
                f"Input [{i}]: Name={demo.get('name')}, "
                f"DOB={demo.get('date_of_birth')}, "
                f"Weight={demo.get('weight_kg')}, "
                f"Condition={demo.get('original_claim_condition')}"
            )

        # Step 1: Group by person
        groups = self._group_demographics_by_person(demographics)
        self.logger.info(f"Grouped into {len(groups)} person(s)")

        # Step 2: Merge each group
        merged_list = []
        for group_key, records in groups.items():
            self.logger.info(f"Processing group: {group_key[:60]}...")

            if len(records) == 1:
                # Single record - consolidate references
                record = records[0].copy()
                record['page_references'] = self._merge_page_references([record])
                merged_list.append(record)
                self.logger.info(f"  → Single record, no merge needed")
            else:
                # Multiple records - merge intelligently
                self.logger.info(f"  → Merging {len(records)} records into ONE")
                merged = self._merge_person_records(records)
                merged_list.append(merged)

        self.logger.info("=" * 80)
        self.logger.info(f"✅ Output: {len(merged_list)} demographic record(s)")
        self.logger.info("=" * 80)

        return merged_list

    def _group_demographics_by_person(
            self,
            demographics: List[Dict[str, Any]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Group demographics by person

        RULE: Same DOB + name similarity > 80% = SAME PERSON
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
                parts = existing_key.split('|SPLIT|')
                existing_name = parts[0]
                existing_dob = parts[1] if len(parts) > 1 else ''

                # Calculate name similarity
                if name and existing_name:
                    name_similarity = SequenceMatcher(None, name, existing_name).ratio()
                else:
                    name_similarity = 0.0

                is_match = False

                # RULE: Same DOB + similar name (80%)
                if dob and existing_dob and dob == existing_dob:
                    if name_similarity >= 0.80:
                        is_match = True
                        self.logger.debug(
                            f"✓ MATCH: Same DOB + {name_similarity:.0%} name similarity"
                        )

                # RULE: Very similar name (90%)
                elif name_similarity >= 0.90:
                    is_match = True
                    self.logger.debug(
                        f"✓ MATCH: {name_similarity:.0%} name similarity"
                    )

                if is_match and name_similarity > best_similarity:
                    matched_key = existing_key
                    best_similarity = name_similarity

            # Add to group
            if matched_key:
                groups[matched_key].append(demo)
                self.logger.debug(f"Added to existing group")
            else:
                key = f"{name}|SPLIT|{dob}"
                groups[key] = [demo]
                self.logger.debug(f"Created new group")

        return groups

    def _normalize_name(self, name: str) -> str:
        """Normalize name for comparison"""
        if not name:
            return ""

        name = name.lower().strip()

        titles = ['dr', 'dr.', 'mr', 'mr.', 'mrs', 'mrs.', 'ms', 'ms.', 'miss']
        for title in titles:
            if name.startswith(title + ' '):
                name = name[len(title):].strip()

        import string
        name = name.translate(str.maketrans('', '', string.punctuation))
        name = ' '.join(name.split())

        return name

    def _merge_person_records(
            self,
            records: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Intelligently merge multiple records for same person

        Strategy:
        - Name: LONGEST (most complete)
        - DOB: MOST COMMON
        - Height/Weight: Average if ±10, else first
        - Condition: EARLIEST DATED (prefer dated over undated)
        - Diagnosis Date: EARLIEST
        - Page Refs: MERGE and GROUP by file
        """
        merged = {}

        self.logger.info(f"📝 Merging {len(records)} records:")
        for i, rec in enumerate(records):
            self.logger.debug(
                f"  [{i}] Name={rec.get('name')}, "
                f"Cond={rec.get('original_claim_condition')}, "
                f"DiagDate={rec.get('diagnosis_date')}"
            )

        # 1. NAME - longest
        names = [r.get('name', '') for r in records if r.get('name')]
        merged['name'] = max(names, key=len) if names else None

        # 2. DOB - most common
        dobs = [r.get('date_of_birth') for r in records if r.get('date_of_birth')]
        if dobs:
            dob_counts = Counter(dobs)
            merged['date_of_birth'] = dob_counts.most_common(1)[0][0]
        else:
            merged['date_of_birth'] = None

        # 3. HEIGHT - average if close
        heights = [r.get('height_cm') for r in records if r.get('height_cm')]
        if heights:
            if len(heights) > 1 and max(heights) - min(heights) <= 10:
                merged['height_cm'] = round(sum(heights) / len(heights), 1)
            else:
                merged['height_cm'] = heights[0]
        else:
            merged['height_cm'] = None

        # 4. WEIGHT - average if close
        weights = [r.get('weight_kg') for r in records if r.get('weight_kg')]
        if weights:
            if len(weights) > 1 and max(weights) - min(weights) <= 10:
                merged['weight_kg'] = round(sum(weights) / len(weights), 1)
            else:
                merged['weight_kg'] = weights[0]
        else:
            merged['weight_kg'] = None

        # 5. CONDITIONS - earliest dated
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
            with_dates = [c for c in conditions_with_dates if c['has_date']]
            without_dates = [c for c in conditions_with_dates if not c['has_date']]

            if with_dates:
                # Use earliest dated
                with_dates.sort(key=lambda x: x['date'])
                merged['original_claim_condition'] = with_dates[0]['condition']
                merged['diagnosis_date'] = with_dates[0]['date']
                self.logger.info(
                    f"  Condition (dated): {merged['original_claim_condition']} ({merged['diagnosis_date']})"
                )
            else:
                # No dates, use longest
                primary_condition = max([c['condition'] for c in without_dates], key=len)
                merged['original_claim_condition'] = primary_condition
                merged['diagnosis_date'] = None
                self.logger.info(
                    f"  Condition (undated): {merged['original_claim_condition']}"
                )

            # Store all conditions
            merged['all_conditions'] = list(set([c['condition'] for c in conditions_with_dates]))
            self.logger.info(f"  All conditions: {merged['all_conditions']}")
        else:
            merged['original_claim_condition'] = None
            merged['diagnosis_date'] = None
            merged['all_conditions'] = []

        # 6. PAGE REFERENCES - merge and group by file
        merged['page_references'] = self._merge_page_references(records)

        self.logger.info(
            f"✅ Merged: Name={merged['name']}, "
            f"DOB={merged['date_of_birth']}, "
            f"Weight={merged['weight_kg']}"
        )

        return merged

    def _merge_page_references(
            self,
            records: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Merge page references and group by file"""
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
                grouped_refs.append({'file_name': file_name, 'page_number': unique_pages[0]})
            else:
                grouped_refs.append({'file_name': file_name, 'page_number': unique_pages})

        return grouped_refs