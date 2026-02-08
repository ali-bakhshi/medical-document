"""
Summarization Service - Generates human-readable summaries
"""
import logging
from typing import Dict, Any, List
from datetime import datetime

from ...infrastructure.llm.llm_interface import ILLMService, LLMMessage

logger = logging.getLogger(__name__)


class SummarizationService:
    """
    Service for generating human-readable summaries from extracted data

    This service takes structured extraction results and generates
    formatted summaries for Claims Consultants to review.
    """

    def __init__(self, llm_service: ILLMService):
        self.llm_service = llm_service

    async def generate_medical_summary(
            self,
            extracted_data: Dict[str, Any],
            claimant_name: str = "the claimant"
    ) -> str:
        """
        Generate a comprehensive medical summary from extracted data

        Args:
            extracted_data: Collated extraction results
            claimant_name: Name of the claimant for personalization

        Returns:
            Formatted medical summary text
        """
        logger.info("Generating medical summary")

        # Build summary sections
        sections = []

        # Section 1: Claimant Details
        if "ClaimantDemographicsAgent" in extracted_data:
            sections.append(self._format_demographics_section(
                extracted_data["ClaimantDemographicsAgent"]
            ))

        # Section 2: Documents Summarized
        if "DocumentMetadataAgent" in extracted_data:
            sections.append(self._format_documents_section(
                extracted_data["DocumentMetadataAgent"]
            ))

        # Section 3: Medical Practitioners
        if "MedicalPractitionerAgent" in extracted_data:
            sections.append(self._format_practitioners_section(
                extracted_data["MedicalPractitionerAgent"]
            ))

        # Section 4: Medical Summary (Clinical Information)
        sections.append(self._format_clinical_summary(extracted_data))

        # Section 5: Medical History Timeline
        if "MedicalHistoryAgent" in extracted_data:
            sections.append(self._format_history_section(
                extracted_data["MedicalHistoryAgent"]
            ))

        # Combine all sections
        full_summary = "\n\n".join(filter(None, sections))

        return full_summary

    def _format_demographics_section(self, data: List[Dict]) -> str:
        """Format claimant demographics section"""
        if not data or not any(d for d in data):
            return ""

        # Get the most complete record
        demographics = max(data, key=lambda x: sum(
            1 for v in x.values() if v is not None
        ))

        lines = ["## CLAIMANT DETAILS"]

        if demographics.get("name"):
            lines.append(f"Name: {demographics['name']}")
        if demographics.get("date_of_birth"):
            lines.append(f"Date of Birth: {demographics['date_of_birth']}")
        if demographics.get("height_cm"):
            lines.append(f"Height: {demographics['height_cm']} cm")
        if demographics.get("weight_kg"):
            lines.append(f"Weight: {demographics['weight_kg']} kg")
        if demographics.get("original_claim_condition"):
            lines.append(f"Original Claim Condition: {demographics['original_claim_condition']}")
        if demographics.get("diagnosis_date"):
            lines.append(f"Diagnosis Date: {demographics['diagnosis_date']}")

        return "\n".join(lines)

    def _format_documents_section(self, data: List[Dict]) -> str:
        """Format documents summarized section"""
        if not data:
            return ""

        lines = ["## DOCUMENTS SUMMARIZED"]

        for doc in data:
            doc_type = doc.get("document_type", "Unknown")
            date = doc.get("report_date", "Date unknown")
            author = doc.get("author_provider", "Unknown provider")
            pages = doc.get("page_count", "?")

            lines.append(f"- {doc_type} ({pages} pages)")
            lines.append(f"  Date: {date}")
            lines.append(f"  Author: {author}")

        return "\n".join(lines)

    def _format_practitioners_section(self, data: List[Dict]) -> str:
        """Format medical practitioners section"""
        if not data:
            return ""

        lines = ["## MEDICAL PRACTITIONERS"]

        for prac in data:
            name = prac.get("provider_name", "Unknown")
            role = prac.get("title_role", "Not stated")
            first_apt = prac.get("date_of_first_appointment", "Not stated")
            recent_apt = prac.get("date_of_most_recent_appointment", "Not stated")
            consult_type = prac.get("consultation_type", "Not stated")

            lines.append(f"\n**{name}** - {role}")
            lines.append(f"First appointment: {first_apt}")
            lines.append(f"Most recent: {recent_apt}")
            lines.append(f"Type: {consult_type}")

        return "\n".join(lines)

    def _format_clinical_summary(self, extracted_data: Dict[str, Any]) -> str:
        """Format clinical information summary"""
        lines = ["## MEDICAL SUMMARY"]

        # Diagnosis
        if "DiagnosisAgent" in extracted_data:
            diag_data = extracted_data["DiagnosisAgent"]
            if diag_data and diag_data[0].get("diagnoses"):
                lines.append("\n### Diagnoses")
                for diag in diag_data[0]["diagnoses"]:
                    condition = diag.get("condition")
                    date = diag.get("diagnosis_date", "Date not stated")
                    doctor = diag.get("diagnosing_doctor", "Not stated")
                    lines.append(f"- {condition} (Diagnosed: {date}, By: {doctor})")

        # Symptoms
        if "DiagnosisAgent" in extracted_data:
            diag_data = extracted_data["DiagnosisAgent"]
            if diag_data and diag_data[0].get("symptoms"):
                lines.append("\n### Symptoms")
                for symptom in diag_data[0]["symptoms"]:
                    symp_text = symptom.get("symptom")
                    severity = symptom.get("severity", "")
                    lines.append(f"- {symp_text}" + (f" ({severity})" if severity else ""))

        # Medications
        if "MedicationAgent" in extracted_data:
            med_data = extracted_data["MedicationAgent"]
            if med_data and med_data[0].get("medications"):
                lines.append("\n### Current Medications")
                for med in med_data[0]["medications"]:
                    name = med.get("medication_name")
                    dosage = med.get("dosage", "")
                    freq = med.get("frequency", "")
                    lines.append(f"- {name}" + (f" {dosage}" if dosage else "") + (f" {freq}" if freq else ""))

        # Functional Limitations
        if "FunctionalLimitationsAgent" in extracted_data:
            func_data = extracted_data["FunctionalLimitationsAgent"]
            if func_data:
                lines.append("\n### Functional Capacity")
                for activity in func_data:
                    name = activity.get("activity_name")
                    level = activity.get("can_perform")
                    lines.append(f"- {name}: {level}")

        # RTW Status
        if "RTWAgent" in extracted_data:
            rtw_data = extracted_data["RTWAgent"]
            if rtw_data and rtw_data[0].get("rtw_prognosis"):
                prognosis = rtw_data[0]["rtw_prognosis"]
                lines.append("\n### Return to Work")
                if prognosis.get("likelihood"):
                    lines.append(f"Prognosis: {prognosis['likelihood']}")
                if prognosis.get("expected_timeframe"):
                    lines.append(f"Expected timeframe: {prognosis['expected_timeframe']}")

        return "\n".join(lines)

    def _format_history_section(self, data: List[Dict]) -> str:
        """Format medical history timeline"""
        if not data or not data[0].get("medical_history_timeline"):
            return ""

        lines = ["## MEDICAL HISTORY TIMELINE"]

        # Sort events chronologically
        events = sorted(
            data[0]["medical_history_timeline"],
            key=lambda x: x.get("event_date", "9999")
        )

        current_month_year = None
        for event in events:
            date = event.get("event_date", "Date unknown")
            description = event.get("event_description")
            doctor = event.get("treating_doctor", "")

            # Group by month/year if possible
            month_year = date[:7] if len(date) >= 7 else date
            if month_year != current_month_year:
                lines.append(f"\n**{month_year}**")
                current_month_year = month_year

            lines.append(f"- {date}: {description}" + (f" ({doctor})" if doctor else ""))

        return "\n".join(lines)