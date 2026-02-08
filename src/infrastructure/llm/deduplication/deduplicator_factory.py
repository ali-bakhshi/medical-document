# src/infrastructure/llm/deduplication/deduplicator_factory.py
"""
Factory for creating domain-specific deduplicators
Centralized configuration and instantiation
UPDATED: Now includes RTW and Functional Limitations deduplicators
"""
import logging
from typing import Dict, Any, Optional
from enum import Enum

from ..llm_interface import ILLMService
from .react_diagnosis_dedup import ReActDiagnosisDeduplicator
from .react_medication_dedup import ReActMedicationDeduplicator
from .react_pathology_dedup import ReActPathologyDeduplicator
from .react_treatment_dedup import ReActTreatmentDeduplicator
from .react_bps_factors_dedup import ReActBPSFactorsDeduplicator
from .react_practitioner_dedup import ReActPractitionerDeduplicator
from .react_demographics_dedup import ReActClaimantDemographicsDeduplicator
from .react_rtw_dedup import ReActRTWDeduplicator
from .react_functional_limitations_dedup import ReActFunctionalLimitationsDeduplicator

logger = logging.getLogger(__name__)


class AgentType(str, Enum):
    """Agent types that support deduplication"""
    DIAGNOSIS = "DiagnosisAgent"
    MEDICATION = "MedicationAgent"
    PATHOLOGY = "PathologyAgent"
    TREATMENT = "TreatmentAgent"
    BPS_FACTORS = "BPSFactorsAgent"
    PRACTITIONER = "MedicalPractitionerAgent"
    DEMOGRAPHICS = "ClaimantDemographicsAgent"
    RTW = "RTWAgent"
    FUNCTIONAL_LIMITATIONS = "FunctionalLimitationsAgent"


class DeduplicatorFactory:
    """Factory for creating and managing deduplicators"""

    # Default configurations per agent type
    DEFAULT_CONFIGS = {
        AgentType.DIAGNOSIS: {
            "confidence_threshold": 0.75,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        AgentType.MEDICATION: {
            "confidence_threshold": 0.80,  # Very high for medications
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        AgentType.PATHOLOGY: {
            "confidence_threshold": 0.75,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        AgentType.TREATMENT: {
            "confidence_threshold": 0.70,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        AgentType.BPS_FACTORS: {
            "confidence_threshold": 0.70,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        AgentType.PRACTITIONER: {
            "confidence_threshold": 0.70,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        AgentType.DEMOGRAPHICS: {
            "confidence_threshold": 0.70,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        AgentType.RTW: {  # NEW
            "confidence_threshold": 0.70,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        AgentType.FUNCTIONAL_LIMITATIONS: {  # NEW
            "confidence_threshold": 0.70,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        }
    }

    def __init__(self, llm_service: ILLMService, custom_configs: Optional[Dict[AgentType, Dict[str, Any]]] = None):
        self.llm_service = llm_service
        self.custom_configs = custom_configs or {}
        self._deduplicators = {}
        self.logger = logging.getLogger(__name__)

    def get_deduplicator(self, agent_type: AgentType):
        """Get or create deduplicator for agent type"""
        if agent_type not in self._deduplicators:
            self._deduplicators[agent_type] = self._create_deduplicator(agent_type)
        return self._deduplicators[agent_type]

    def _create_deduplicator(self, agent_type: AgentType):
        """Create deduplicator based on agent type"""
        # Merge default and custom configs
        config = {**self.DEFAULT_CONFIGS.get(agent_type, {}), **self.custom_configs.get(agent_type, {})}

        self.logger.info(f"Creating deduplicator for {agent_type.value} with config: {config}")

        # Map agent type to deduplicator class
        deduplicator_map = {
            AgentType.DIAGNOSIS: ReActDiagnosisDeduplicator,
            AgentType.MEDICATION: ReActMedicationDeduplicator,
            AgentType.PATHOLOGY: ReActPathologyDeduplicator,
            AgentType.TREATMENT: ReActTreatmentDeduplicator,
            AgentType.BPS_FACTORS: ReActBPSFactorsDeduplicator,
            AgentType.PRACTITIONER: ReActPractitionerDeduplicator,
            AgentType.DEMOGRAPHICS: ReActClaimantDemographicsDeduplicator,
            AgentType.RTW: ReActRTWDeduplicator,  # NEW
            AgentType.FUNCTIONAL_LIMITATIONS: ReActFunctionalLimitationsDeduplicator  # NEW
        }

        deduplicator_class = deduplicator_map.get(agent_type)
        if not deduplicator_class:
            raise ValueError(f"No deduplicator found for {agent_type}")

        return deduplicator_class(self.llm_service, **config)

    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics from all deduplicators"""
        return {
            agent_type.value: dedup.get_stats()
            for agent_type, dedup in self._deduplicators.items()
        }

    def reset_all_stats(self):
        """Reset statistics for all deduplicators"""
        for dedup in self._deduplicators.values():
            dedup.reset_stats()