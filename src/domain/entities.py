"""
Core domain entities representing the business concepts
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Dict, Any
from enum import Enum
from .value_objects import (
    DocumentType, PageReference, ConfidenceScore,
    DateRange, PerformanceLevel, ConsultationType
)


class ClaimType(Enum):
    """Types of insurance claims"""
    AWARE_IP = "aware_ip"
    RETAIL_TPD = "retail_tpd"
    RETAIL_IP = "retail_ip"


class DocumentCategory(Enum):
    """Categories of medical documents"""
    GP_REPORT = "gp_report"
    SPECIALIST_REPORT = "specialist_report"
    PATHOLOGY_REPORT = "pathology_report"
    IMAGING_REPORT = "imaging_report"
    MEDICAL_CERTIFICATE = "medical_certificate"
    QUESTIONNAIRE = "questionnaire"
    PATIENT_NOTES = "patient_notes"
    OTHER = "other"


@dataclass
class Claimant:
    """Represents the person making the claim"""
    name: Optional[str] = None
    date_of_birth: Optional[datetime] = None
    height: Optional[float] = None  # in cm
    weight: Optional[float] = None  # in kg
    claim_condition: Optional[str] = None
    diagnosis_date: Optional[datetime] = None

    def __post_init__(self):
        """Validate claimant data"""
        if self.height and (self.height < 50 or self.height > 300):
            raise ValueError(f"Invalid height: {self.height}")
        if self.weight and (self.weight < 20 or self.weight > 500):
            raise ValueError(f"Invalid weight: {self.weight}")


@dataclass
class MedicalDocument:
    """Represents a medical document being processed"""
    file_name: str
    document_type: DocumentType
    category: DocumentCategory
    upload_date: datetime
    total_pages: int
    content: Optional[str] = None
    confidence_score: Optional[ConfidenceScore] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_summarizable(self) -> bool:
        """Check if document should be summarized by AI"""
        # Based on requirement 1.02.01
        return self.metadata.get("required_for_medical_summary", False)


@dataclass
class MedicalPractitioner:
    """Represents a healthcare provider (Requirement 1.03.03)"""
    provider_name: str
    title_role: str = "Not stated"
    date_of_first_appointment: Optional[datetime] = None
    date_of_most_recent_appointment: Optional[datetime] = None
    consultation_type: ConsultationType = ConsultationType.UNKNOWN
    is_regular_treater: bool = False
    page_references: List[PageReference] = field(default_factory=list)

    def __str__(self) -> str:
        return f"{self.title_role} {self.provider_name}"


@dataclass
class FunctionalLimitation:
    """Represents ability to perform an activity (Requirement 1.03.08, 1.03.09)"""
    activity_name: str
    performance_level: PerformanceLevel
    comments: Optional[str] = None
    is_self_reported: bool = False
    assessment_date: Optional[datetime] = None
    page_references: List[PageReference] = field(default_factory=list)
    assessed_by: Optional[str] = None  # Medical practitioner name


@dataclass
class Medication:
    """Represents prescribed medication (Requirement 1.03.10)"""
    medication_name: str
    dosage: Optional[str] = None
    frequency: Optional[str] = None
    start_date: Optional[datetime] = None
    last_prescribed_date: Optional[datetime] = None
    prescribing_doctor: Optional[str] = None
    dosage_changes: List[Dict[str, Any]] = field(default_factory=list)
    page_references: List[PageReference] = field(default_factory=list)


@dataclass
class PathologyResult:
    """Represents pathology test results (Requirement 1.03.11)"""
    test_date: datetime
    test_name: str
    reference_range: Optional[str] = None
    test_value: Optional[str] = None
    is_within_range: Optional[bool] = None
    page_references: List[PageReference] = field(default_factory=list)


@dataclass
class Diagnosis:
    """Represents a medical diagnosis (Requirement 1.03.05)"""
    condition: str
    diagnosis_date: Optional[datetime] = None
    diagnosing_doctor: Optional[str] = None
    symptoms: List[str] = field(default_factory=list)
    investigations: List[str] = field(default_factory=list)
    page_references: List[PageReference] = field(default_factory=list)


@dataclass
class Treatment:
    """Represents treatment information (Requirement 1.03.06)"""
    treatment_type: str
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    response: Optional[str] = None
    treating_practitioner: Optional[str] = None
    future_plan: Optional[str] = None
    page_references: List[PageReference] = field(default_factory=list)


@dataclass
class ReturnToWork:
    """Represents return to work information (Requirement 1.03.07)"""
    certified_off_work_start: Optional[datetime] = None
    certified_off_work_end: Optional[datetime] = None
    can_perform_suitable_duties: Optional[bool] = None
    rtw_prognosis: Optional[str] = None
    capacity_to_work_future: Optional[str] = None
    certifying_doctor: Optional[str] = None
    page_references: List[PageReference] = field(default_factory=list)


@dataclass
class BPSFactor:
    """Represents Bio-Psycho-Social factors (Requirement 1.03.07)"""
    factor_type: str  # e.g., "social", "psychological", "biological"
    description: str
    impact: Optional[str] = None
    is_barrier: bool = False
    page_references: List[PageReference] = field(default_factory=list)


@dataclass
class MedicalHistoryEvent:
    """Represents a key medical event (Requirement 1.04.01)"""
    event_date: datetime
    event_description: str
    treating_doctor: Optional[str] = None
    page_references: List[PageReference] = field(default_factory=list)

    def __lt__(self, other):
        """Allow sorting by date"""
        return self.event_date < other.event_date


@dataclass
class MedicalSummary:
    """Aggregates all extracted medical information for a claim"""
    claim_id: str
    claim_type: ClaimType
    claimant: Claimant
    documents: List[MedicalDocument]
    practitioners: List[MedicalPractitioner]
    diagnoses: List[Diagnosis]
    treatments: List[Treatment]
    medications: List[Medication]
    pathology_results: List[PathologyResult]
    functional_limitations: List[FunctionalLimitation]
    return_to_work: Optional[ReturnToWork]
    bps_factors: List[BPSFactor]
    medical_history: List[MedicalHistoryEvent]
    family_history: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)

    def get_chronological_history(self) -> List[MedicalHistoryEvent]:
        """Return medical history sorted chronologically"""
        return sorted(self.medical_history)

    def get_current_medications(self) -> List[Medication]:
        """Return medications that are currently active"""
        return [m for m in self.medications if m.last_prescribed_date]