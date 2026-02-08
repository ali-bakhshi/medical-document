"""
Pathology Agent - Extracts pathology test results
Implements Requirement 1.03.11
"""
from typing import List, Optional, Dict
from pydantic import BaseModel, Field

from ..base_agent import BaseAgent
from config.prompts import AgentPrompts


class PathologyResult(BaseModel):
    """Individual pathology test result"""
    test_date: str = Field(description="Date in dd/mm/yyyy format")
    test_name: str = Field(description="Name of the test")
    test_value: str = Field(description="Result value with units")
    reference_range: str = Field(default="Not stated", description="Normal range for test")
    within_range: str = Field(default="Not stated", description="normal | high | low | critical")
    ordering_doctor: Optional[str] = Field(default=None)
    laboratory: Optional[str] = Field(default=None)
    interpretation: Optional[str] = Field(default=None, description="Pathologist interpretation")
    page_numbers: List[int] = Field(default_factory=list)


class PathologyExtraction(BaseModel):
    """Complete pathology extraction"""
    pathology_results: List[PathologyResult] = Field(default_factory=list)


class PathologyAgent(BaseAgent[PathologyExtraction]):
    """Agent responsible for extracting pathology results"""

    def __init__(self, llm_service):
        super().__init__(
            llm_service=llm_service,
            agent_name="PathologyAgent",
            prompt_template=AgentPrompts.PATHOLOGY
        )

    def get_response_model(self) -> type[PathologyExtraction]:
        return PathologyExtraction

    def build_prompt(self, document_text: str, page_dict: Dict[int, str], **kwargs) -> str:
        page_info = "\n\n".join([
            f"=== PAGE {page_num} ===\n{content}"
            for page_num, content in sorted(page_dict.items())
        ])
        return f"""
Extract pathology test results and laboratory findings.

DOCUMENT CONTENT:
{page_info}

Please extract all pathology information following the format specified.
"""