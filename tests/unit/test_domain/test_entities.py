"""
Unit tests for domain entities
"""
import pytest
from datetime import datetime

from src.domain.entities import (
    Claimant, MedicalPractitioner, FunctionalLimitation,
    Medication, Diagnosis
)
from src.domain.value_objects import (
    PerformanceLevel, ConsultationType, PageReference
)


class TestClaimant:
    """Test Claimant entity"""

    def test_create_valid_claimant(self):
        """Test creating valid claimant"""
        claimant = Claimant(
            name="John Smith",
            date_of_birth=datetime(1980, 1, 1),
            height=175.0,
            weight=80.0,
            claim_condition="Back pain"
        )
        assert claimant.name == "John Smith"
        assert claimant.height == 175.0

    def test_invalid_height_raises_error(self):
        """Test that invalid height raises ValueError"""
        with pytest.raises(ValueError, match="Invalid height"):
            Claimant(height=500.0)

    def test_invalid_weight_raises_error(self):
        """Test that invalid weight raises ValueError"""
        with pytest.raises(ValueError, match="Invalid weight"):
            Claimant(weight=600.0)


class TestMedicalPractitioner:
    """Test MedicalPractitioner entity"""

    def test_create_practitioner(self):
        """Test creating medical practitioner"""
        practitioner = MedicalPractitioner(
            provider_name="Dr. Sarah Johnson",
            title_role="GP",
            date_of_first_appointment=datetime(2024, 1, 1),
            consultation_type=ConsultationType.REGULAR_TREATER
        )
        assert practitioner.provider_name == "Dr. Sarah Johnson"
        assert str(practitioner) == "GP Dr. Sarah Johnson"

    def test_practitioner_with_page_references(self):
        """Test practitioner with page references"""
        refs = [
            PageReference(file_name="test.pdf", page_number=1),
            PageReference(file_name="test.pdf", page_number=3)
        ]
        practitioner = MedicalPractitioner(
            provider_name="Dr. Smith",
            page_references=refs
        )
        assert len(practitioner.page_references) == 2


class TestFunctionalLimitation:
    """Test FunctionalLimitation entity"""

    def test_create_limitation(self):
        """Test creating functional limitation"""
        limitation = FunctionalLimitation(
            activity_name="Walking",
            performance_level=PerformanceLevel.PARTIALLY,
            comments="Can walk short distances",
            is_self_reported=False
        )
        assert limitation.activity_name == "Walking"
        assert limitation.performance_level == PerformanceLevel.PARTIALLY

    def test_self_reported_vs_assessed(self):
        """Test distinction between self-reported and assessed"""
        self_reported = FunctionalLimitation(
            activity_name="Standing",
            performance_level=PerformanceLevel.CANNOT_PERFORM,
            is_self_reported=True
        )
        assessed = FunctionalLimitation(
            activity_name="Standing",
            performance_level=PerformanceLevel.CAN_PERFORM,
            is_self_reported=False,
            assessed_by="Dr. Johnson"
        )
        assert self_reported.is_self_reported
        assert not assessed.is_self_reported
        assert assessed.assessed_by == "Dr. Johnson"