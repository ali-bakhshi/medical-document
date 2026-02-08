"""
Functional Limitations Agent - Extracts physical and psychological activities
Implements Requirements 1.03.08 and 1.03.09
"""
from typing import List, Optional, Dict
from pydantic import BaseModel, Field
from datetime import datetime

from ..base_agent import BaseAgent
from ...domain.value_objects import PerformanceLevel


class ActivityExtraction(BaseModel):
    """Extracted activity information"""
    activity_name: str = Field(description="Name of the activity")
    can_perform: str = Field(
        description="yes/no/partially/Not stated"
    )
    comments: Optional[str] = Field(
        default=None,
        description="Any comments or observations"
    )
    page_number: List[int] = Field(
        description="Page numbers where mentioned"
    )
    self_reported_or_assessed: str = Field(
        default="Not stated",
        description="Whether self-reported or assessed by practitioner"
    )
    date: Optional[str] = Field(
        default=None,
        description="Date in dd/mm/yyyy format if available"
    )


class FunctionalLimitationsExtraction(BaseModel):
    """Collection of activities"""
    activities: List[ActivityExtraction] = Field(
        default_factory=list,
        description="List of extracted activities"
    )


class FunctionalLimitationsAgent(BaseAgent[FunctionalLimitationsExtraction]):
    """
    Agent responsible for extracting functional limitations

    Extracts information about claimant's ability to perform various
    physical and psychological activities as per requirements 1.03.08 and 1.03.09
    """

    SYSTEM_PROMPT = '''
ROLE:
You are a medical assessment data extraction assistant.
Your job is to extract information about a person's ability to perform 
various activities based on medical practitioner documentation.

TASK:
Identify and summarize each activity mentioned and indicate whether the claimant:
- Can perform it
- Cannot perform it  
- Can partially perform it
- Not stated if unclear

WHAT TO EXTRACT:
- Activity name (as stated or closely implied)
- Performance level (yes/no/partially/Not stated)
- Comments or observations if available
- All page numbers where the activity is mentioned
- Whether activity limitation is self-reported or assessed by medical practitioner
- Date in dd/mm/yyyy format if available, else "Not stated"

PHYSICAL ACTIVITIES TO LOOK FOR:
Standing, Walking, Bending, Kneeling, Sitting, Driving, 
Lifting (<5kg, 5-15kg, >15kg), Carrying (<5kg, 5-15kg, >15kg),
Manual dexterity, Typing, Phone use, Leaving the house

PSYCHOLOGICAL ACTIVITIES TO LOOK FOR:
Concentration, Motivation, Memory, Energy, Social interaction,
Problem solving, Retention of information

NOTES:
- Extract only explicit activity limitations, do not infer beyond documentation
- If something is unclear, mark as "Not stated"
- Include as many relevant activities as possible
- Every extraction MUST include page numbers
- If page numbers are multiple, include ALL page numbers
- Present chronologically if dates are available

OUTPUT:
Return a JSON object with an "activities" array containing activity objects.
'''

    def __init__(self, llm_service):
        super().__init__(
            llm_service=llm_service,
            agent_name="FunctionalLimitationsAgent",
            prompt_template=self.SYSTEM_PROMPT
        )

    def get_response_model(self) -> type[FunctionalLimitationsExtraction]:
        return FunctionalLimitationsExtraction

    def build_prompt(
            self,
            document_text: str,
            page_dict: Dict[int, str],
            **kwargs
    ) -> str:
        """Build prompt for functional limitations extraction"""
        page_info = "\n\n".join([
            f"=== PAGE {page_num} ===\n{content}"
            for page_num, content in sorted(page_dict.items())
        ])

        return f"""
Extract functional limitation information from the following medical document.

DOCUMENT CONTENT:
{page_info}

Please extract all activities and their performance levels following the format specified.
Ensure you include page numbers for every extraction.
"""
