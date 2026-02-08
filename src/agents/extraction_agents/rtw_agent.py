"""
Return to Work Agent - Extracts RTW capacity and prognosis
Implements Requirement 1.03.07
"""
from typing import List, Optional, Dict
from pydantic import BaseModel, Field

from ..base_agent import BaseAgent
from config.prompts import AgentPrompts


class CertifiedPeriod(BaseModel):
    """Certified period off work"""
    start_date: str = Field(description="Start date in dd/mm/yyyy")
    end_date: str = Field(description="End date or 'ongoing'")
    certifying_doctor: str = Field(description="Doctor name")
    certificate_type: str = Field(description="Type of certificate")
    page_numbers: List[int] = Field(default_factory=list)


class SuitableDuties(BaseModel):
    """Suitable duties capacity"""
    can_perform: str = Field(default="Not stated", description="yes | no | partially")
    duties_description: Optional[str] = Field(default=None)
    modifications_needed: Optional[str] = Field(default=None)
    duration_limitations: Optional[str] = Field(default=None)
    page_numbers: List[int] = Field(default_factory=list)


class RTWPrognosis(BaseModel):
    """Return to work prognosis"""
    expected_timeframe: Optional[str] = Field(default=None)
    likelihood: str = Field(default="Not stated", description="good | fair | poor | guarded")
    barriers: List[str] = Field(default_factory=list)
    facilitators: List[str] = Field(default_factory=list)
    practitioner_opinion: Optional[str] = Field(default=None)
    page_numbers: List[int] = Field(default_factory=list)


class FutureCapacity(BaseModel):
    """Future work capacity"""
    long_term_assessment: Optional[str] = Field(default=None)
    permanent_restrictions: List[str] = Field(default_factory=list)
    improvement_potential: Optional[str] = Field(default=None)
    work_modifications: List[str] = Field(default_factory=list)
    permanent_vs_temporary: str = Field(default="uncertain", description="permanent | temporary")
    page_numbers: List[int] = Field(default_factory=list)


class GraduatedRTWPlan(BaseModel):
    """Graduated return to work plan"""
    has_plan: bool = Field(default=False)
    schedule: Optional[str] = Field(default=None)
    restrictions: List[str] = Field(default_factory=list)
    review_dates: List[str] = Field(default_factory=list)
    page_numbers: List[int] = Field(default_factory=list)


class RTWExtraction(BaseModel):
    """Complete RTW extraction"""
    certified_periods: List[CertifiedPeriod] = Field(default_factory=list)
    suitable_duties: SuitableDuties = Field(default_factory=SuitableDuties)
    rtw_prognosis: RTWPrognosis = Field(default_factory=RTWPrognosis)
    future_capacity: FutureCapacity = Field(default_factory=FutureCapacity)
    graduated_rtw_plan: GraduatedRTWPlan = Field(default_factory=GraduatedRTWPlan)


class RTWAgent(BaseAgent[RTWExtraction]):
    """Agent responsible for extracting return to work information"""

    def __init__(self, llm_service):
        super().__init__(
            llm_service=llm_service,
            agent_name="RTWAgent",
            prompt_template=AgentPrompts.RETURN_TO_WORK
        )

    def get_response_model(self) -> type[RTWExtraction]:
        return RTWExtraction

    def build_prompt(self, document_text: str, page_dict: Dict[int, str], **kwargs) -> str:
        page_info = "\n\n".join([
            f"=== PAGE {page_num} ===\n{content}"
            for page_num, content in sorted(page_dict.items())
        ])
        return f"""
Extract return to work information from the following medical document.

DOCUMENT CONTENT:
{page_info}

Please extract all RTW information following the format specified.
"""