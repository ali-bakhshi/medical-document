"""
BPS Factors Agent - Extracts biopsychosocial factors
Implements Requirement 1.03.07 (BPS section)
"""
from typing import List, Optional, Dict
from pydantic import BaseModel, Field

from ..base_agent import BaseAgent
from config.prompts import AgentPrompts


class BPSFactorChange(BaseModel):
    """Change in BPS factor over time"""
    date: str = Field(description="Date in dd/mm/yyyy")
    change_description: str = Field(description="Description of change")


class BPSFactor(BaseModel):
    """Individual biopsychosocial factor"""
    factor_category: str = Field(description="biological | psychological | social")
    factor_type: str = Field(description="Specific factor name")
    description: str = Field(description="Description of factor")
    barrier_or_facilitator: str = Field(default="neutral", description="barrier | facilitator | both")
    impact_on_recovery: Optional[str] = Field(default=None)
    impact_severity: str = Field(default="Not stated", description="mild | moderate | severe")
    is_modifiable: Optional[bool] = Field(default=None)
    first_documented_date: Optional[str] = Field(default=None)
    changes_over_time: List[BPSFactorChange] = Field(default_factory=list)
    page_numbers: List[int] = Field(default_factory=list)


class BPSSummary(BaseModel):
    """Summary of BPS factors"""
    main_barriers: List[str] = Field(default_factory=list)
    main_facilitators: List[str] = Field(default_factory=list)
    overall_impact_assessment: Optional[str] = Field(default=None)
    recommendations: Optional[str] = Field(default=None)


class BPSFactorsExtraction(BaseModel):
    """Complete BPS factors extraction"""
    bps_factors: List[BPSFactor] = Field(default_factory=list)
    bps_summary: BPSSummary = Field(default_factory=BPSSummary)


class BPSFactorsAgent(BaseAgent[BPSFactorsExtraction]):
    """Agent responsible for extracting biopsychosocial factors"""

    def __init__(self, llm_service):
        super().__init__(
            llm_service=llm_service,
            agent_name="BPSFactorsAgent",
            prompt_template=AgentPrompts.BPS_FACTORS
        )

    def get_response_model(self) -> type[BPSFactorsExtraction]:
        return BPSFactorsExtraction

    def build_prompt(self, document_text: str, page_dict: Dict[int, str], **kwargs) -> str:
        page_info = "\n\n".join([
            f"=== PAGE {page_num} ===\n{content}"
            for page_num, content in sorted(page_dict.items())
        ])
        return f"""
Extract biopsychosocial (BPS) factors from the following medical document.

DOCUMENT CONTENT:
{page_info}

Please extract all BPS factors following the format specified.
"""