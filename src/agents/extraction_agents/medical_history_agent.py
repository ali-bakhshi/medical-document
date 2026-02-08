"""
Medical History Agent - Extracts medical timeline and family history
Implements Requirements 1.04.01, 1.04.02, 1.03.10 (family history)
"""
from typing import List, Optional, Dict
from pydantic import BaseModel, Field

from ..base_agent import BaseAgent
from config.prompts import AgentPrompts


class MedicalHistoryEvent(BaseModel):
    """Individual medical history event"""
    event_date: str = Field(description="Date in dd/mm/yyyy, mm/yyyy, or yyyy format")
    date_precision: str = Field(default="exact", description="exact | month_year | year_only")
    event_description: str = Field(description="What happened")
    treating_doctor: Optional[str] = Field(default=None)
    event_type: str = Field(description="diagnosis | treatment | investigation | hospitalization")
    significance: str = Field(default="minor", description="major | minor")
    page_numbers: List[int] = Field(default_factory=list)


class FamilyMedicalHistory(BaseModel):
    """Family medical history item"""
    relationship: str = Field(description="Mother, father, sibling, etc.")
    condition: str = Field(description="Medical condition")
    age_of_onset: Optional[str] = Field(default=None)
    relevance_to_claimant: Optional[str] = Field(default=None)
    status: Optional[str] = Field(default=None, description="Health status if mentioned")
    page_numbers: List[int] = Field(default_factory=list)


class ChronologySummary(BaseModel):
    """Summary of medical chronology"""
    earliest_event_date: Optional[str] = Field(default=None)
    most_recent_event_date: Optional[str] = Field(default=None)
    total_events: int = Field(default=0)
    sentinel_events: List[str] = Field(default_factory=list, description="Major turning points")
    gaps_in_history: List[str] = Field(default_factory=list, description="Identified gaps")


class MedicalHistoryExtraction(BaseModel):
    """Complete medical history extraction"""
    medical_history_timeline: List[MedicalHistoryEvent] = Field(default_factory=list)
    family_medical_history: List[FamilyMedicalHistory] = Field(default_factory=list)
    chronology_summary: ChronologySummary = Field(default_factory=ChronologySummary)


class MedicalHistoryAgent(BaseAgent[MedicalHistoryExtraction]):
    """Agent responsible for extracting medical history"""

    def __init__(self, llm_service):
        super().__init__(
            llm_service=llm_service,
            agent_name="MedicalHistoryAgent",
            prompt_template=AgentPrompts.MEDICAL_HISTORY
        )

    def get_response_model(self) -> type[MedicalHistoryExtraction]:
        return MedicalHistoryExtraction

    def build_prompt(self, document_text: str, page_dict: Dict[int, str], **kwargs) -> str:
        page_info = "\n\n".join([
            f"=== PAGE {page_num} ===\n{content}"
            for page_num, content in sorted(page_dict.items())
        ])
        return f"""
Extract medical history timeline and family medical history.

DOCUMENT CONTENT:
{page_info}

Please extract all medical history information following the format specified.
Present events in chronological order.
"""
