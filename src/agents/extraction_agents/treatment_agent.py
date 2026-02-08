"""
Treatment Agent - Extracts treatment and rehabilitation information
Implements Requirement 1.03.06
"""
from typing import List, Optional, Dict
from pydantic import BaseModel, Field

from ..base_agent import BaseAgent
from config.prompts import AgentPrompts


class TreatmentItem(BaseModel):
    """Individual treatment"""
    treatment_type: str = Field(description="Type of treatment")
    start_date: Optional[str] = Field(default=None)
    end_date: Optional[str] = Field(default=None, description="End date or 'ongoing'")
    response: Optional[str] = Field(default=None, description="Response to treatment")
    treating_practitioner: Optional[str] = Field(default=None)
    future_plan: Optional[str] = Field(default=None)
    page_numbers: List[int] = Field(default_factory=list)


class RehabilitationInfo(BaseModel):
    """Rehabilitation information"""
    potential_for_rehab: Optional[str] = Field(default=None)
    suggestions: Optional[str] = Field(default=None)
    current_progress: Optional[str] = Field(default=None)
    rehab_provider: Optional[str] = Field(default=None)
    page_numbers: List[int] = Field(default_factory=list)


class TreatmentExtraction(BaseModel):
    """Complete treatment extraction"""
    treatments: List[TreatmentItem] = Field(default_factory=list)
    rehabilitation: RehabilitationInfo = Field(default_factory=RehabilitationInfo)


class TreatmentAgent(BaseAgent[TreatmentExtraction]):
    """Agent responsible for extracting treatment information"""

    def __init__(self, llm_service):
        super().__init__(
            llm_service=llm_service,
            agent_name="TreatmentAgent",
            prompt_template=AgentPrompts.TREATMENT_MEDICATION
        )

    def get_response_model(self) -> type[TreatmentExtraction]:
        return TreatmentExtraction

    def build_prompt(self, document_text: str, page_dict: Dict[int, str], **kwargs) -> str:
        page_info = "\n\n".join([
            f"=== PAGE {page_num} ===\n{content}"
            for page_num, content in sorted(page_dict.items())
        ])
        return f"""
Extract treatment and rehabilitation information from the following medical document.

DOCUMENT CONTENT:
{page_info}

Please extract all treatment information following the format specified.
"""