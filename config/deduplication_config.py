# config/deduplication_config.py
"""
Centralized deduplication configuration
Easy to tune thresholds and behaviors per agent
UPDATED: Now includes RTW and Functional Limitations
"""
from typing import Dict, Any


class DeduplicationConfig:
    """Configuration for all deduplicators"""

    # ✅ MOVED: Make AGENT_CONFIGS a class variable (not instance variable)
    AGENT_CONFIGS: Dict[str, Dict[str, Any]] = {
        "DiagnosisAgent": {
            "confidence_threshold": 0.75,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        "MedicationAgent": {
            "confidence_threshold": 0.80,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        "PathologyAgent": {
            "confidence_threshold": 0.75,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        "TreatmentAgent": {
            "confidence_threshold": 0.70,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        "BPSFactorsAgent": {
            "confidence_threshold": 0.70,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        "MedicalPractitionerAgent": {
            "confidence_threshold": 0.70,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        "ClaimantDemographicsAgent": {
            "confidence_threshold": 0.70,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        "RTWAgent": {
            "confidence_threshold": 0.70,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        },
        "FunctionalLimitationsAgent": {
            "confidence_threshold": 0.70,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        }
    }

    @classmethod
    def get_config(cls, agent_type: str) -> Dict[str, Any]:
        """Get configuration for specific agent"""
        return cls.AGENT_CONFIGS.get(agent_type, cls._get_default_config())

    @classmethod
    def _get_default_config(cls) -> Dict[str, Any]:
        """Default configuration"""
        return {
            "confidence_threshold": 0.70,
            "cache_ttl_hours": 24,
            "enable_cache": True,
            "enable_validation": True
        }


if __name__ == "__main__":
    print("AGENT_CONFIGS:", DeduplicationConfig.AGENT_CONFIGS)