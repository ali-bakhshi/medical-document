"""
Diagnosis Agent - Extracts diagnoses, symptoms, and investigations
Implements Requirement 1.03.05
"""
from typing import List, Optional, Dict
from pydantic import BaseModel, Field

from ..base_agent import BaseAgent
from config.prompts import AgentPrompts


class DiagnosisItem(BaseModel):
    """Individual diagnosis"""
    condition: str = Field(description="Diagnosed condition")
    diagnosis_date: Optional[str] = Field(default=None, description="Date in dd/mm/yyyy format")
    diagnosing_doctor: Optional[str] = Field(default=None)
    diagnosis_type: str = Field(default="primary", description="primary | secondary | differential | suspected")
    page_numbers: List[int] = Field(default_factory=list)


class SymptomItem(BaseModel):
    """Individual symptom"""
    symptom: str = Field(description="Symptom description")
    onset_date: Optional[str] = Field(default=None)
    severity: Optional[str] = Field(default=None, description="mild | moderate | severe")
    description: Optional[str] = Field(default=None)
    page_numbers: List[int] = Field(default_factory=list)


class InvestigationItem(BaseModel):
    """Individual investigation"""
    investigation_type: str = Field(description="Type of investigation")
    date_performed: Optional[str] = Field(default=None)
    key_findings: str = Field(description="Main findings")
    interpreting_doctor: Optional[str] = Field(default=None)
    page_numbers: List[int] = Field(default_factory=list)


class PatientComplaint(BaseModel):
    """Patient complaint information"""
    chief_complaint: Optional[str] = Field(default=None)
    duration: Optional[str] = Field(default=None)
    onset_description: Optional[str] = Field(default=None)
    page_numbers: List[int] = Field(default_factory=list)


class MedicalCertificate(BaseModel):
    """Medical certificate details"""
    certified_off_work_start: Optional[str] = Field(default=None)
    certified_off_work_end: Optional[str] = Field(default=None)
    partial_work_start: Optional[str] = Field(default=None)
    partial_work_end: Optional[str] = Field(default=None)
    certifying_doctor: Optional[str] = Field(default=None)
    certificate_type: Optional[str] = Field(default=None)
    page_numbers: List[int] = Field(default_factory=list)


class DiagnosisExtraction(BaseModel):
    """Complete diagnosis extraction"""
    diagnoses: List[DiagnosisItem] = Field(default_factory=list)
    symptoms: List[SymptomItem] = Field(default_factory=list)
    investigations: List[InvestigationItem] = Field(default_factory=list)
    patient_complaint: PatientComplaint = Field(default_factory=PatientComplaint)
    medical_certificates: List[MedicalCertificate] = Field(default_factory=list)


class DiagnosisAgent(BaseAgent[DiagnosisExtraction]):
    """Agent responsible for extracting diagnosis information"""

    def __init__(self, llm_service):
        super().__init__(
            llm_service=llm_service,
            agent_name="DiagnosisAgent",
            prompt_template=AgentPrompts.DIAGNOSIS
        )

    def get_response_model(self) -> type[DiagnosisExtraction]:
        return DiagnosisExtraction

    def build_prompt(self, document_text: str, page_dict: Dict[int, str], **kwargs) -> str:
        page_info = "\n\n".join([
            f"=== PAGE {page_num} ===\n{content}"
            for page_num, content in sorted(page_dict.items())
        ])
        return f"""
Extract diagnosis, symptoms, investigations, and medical certificate information.

DOCUMENT CONTENT:
{page_info}

Please extract all diagnostic information following the format specified.
"""