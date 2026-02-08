"""
Medication Agent - Extracts medication information
Implements Requirement 1.03.10
"""
from typing import List, Optional, Dict
from pydantic import BaseModel, Field

from ..base_agent import BaseAgent
from config.prompts import AgentPrompts


class DosageChange(BaseModel):
    """Medication dosage change"""
    date: str = Field(description="Date of change in dd/mm/yyyy")
    old_dosage: str = Field(description="Previous dosage")
    new_dosage: str = Field(description="New dosage")
    reason: Optional[str] = Field(default=None)


class MedicationItem(BaseModel):
    """Individual medication"""
    medication_name: str = Field(description="Name of medication")
    dosage: Optional[str] = Field(default=None)
    frequency: Optional[str] = Field(default=None)
    start_date: Optional[str] = Field(default=None)
    last_prescribed_date: Optional[str] = Field(default=None)
    prescribing_doctor: Optional[str] = Field(default=None)
    dosage_changes: List[DosageChange] = Field(default_factory=list)
    status: str = Field(default="current", description="current | discontinued | as_needed")
    page_numbers: List[int] = Field(default_factory=list)


class MedicationExtraction(BaseModel):
    """Complete medication extraction"""
    medications: List[MedicationItem] = Field(default_factory=list)


class MedicationAgent(BaseAgent[MedicationExtraction]):
    """Agent responsible for extracting medication information"""

    def __init__(self, llm_service):
        super().__init__(
            llm_service=llm_service,
            agent_name="MedicationAgent",
            prompt_template=AgentPrompts.TREATMENT_MEDICATION
        )

    def get_response_model(self) -> type[MedicationExtraction]:
        return MedicationExtraction

    def build_prompt(self, document_text: str, page_dict: Dict[int, str], **kwargs) -> str:
        page_info = "\n\n".join([
            f"=== PAGE {page_num} ===\n{content}"
            for page_num, content in sorted(page_dict.items())
        ])
        return f"""
Extract medication information from the following medical document.

Focus specifically on medications section.

DOCUMENT CONTENT:
{page_info}

Please extract all medication information following the format specified.
"""