"""
Medical Practitioner Agent - Extracts healthcare provider information
Implements Requirement 1.03.03
"""
from typing import List, Optional, Dict
from pydantic import BaseModel, Field

from ..base_agent import BaseAgent


class PractitionerExtraction(BaseModel):
    """Extracted practitioner information"""
    provider_name: str = Field(
        description="Doctor or medical practitioner's name or institute"
    )
    title_role: str = Field(
        default="Not stated",
        description="Title or role (GP, Specialist, Physiotherapist, etc.)"
    )
    date_of_first_appointment: Optional[str] = Field(
        default=None,
        description="Date of first appointment in dd/mm/yyyy format"
    )
    date_of_most_recent_appointment: Optional[str] = Field(
        default=None,
        description="Date of most recent appointment in dd/mm/yyyy format"
    )
    consultation_type: str = Field(
        default="Not stated",
        description="Regular treater or one-off consultation"
    )
    page_number: List[int] = Field(
        description="Page numbers where mentioned"
    )


class MedicalPractitionerExtraction(BaseModel):
    """Collection of medical practitioners"""
    medical_practitioners: List[PractitionerExtraction] = Field(
        default_factory=list,
        description="List of extracted practitioners"
    )


class MedicalPractitionerAgent(BaseAgent[MedicalPractitionerExtraction]):
    """
    Agent responsible for extracting medical practitioner information

    Extracts details about healthcare providers who have treated or
    consulted with the claimant as per requirement 1.03.03
    """

    SYSTEM_PROMPT = '''
ROLE:
You are a data extraction assistant specializing in identifying medical 
practitioners from medical documents.

TASK:
Extract details about every medical practitioner mentioned who has treated,
assessed, or consulted with the claimant medically.

WHAT TO EXTRACT:
- Doctor or practitioner's name OR medical institute name
- Title or role (GP, Specialist, Physiotherapist, Psychologist, FRACGP, B. Med Sci / MD, Dip CH, etc.)
- Dates of appointments in dd/mm/yyyy format if mentioned
- Whether regular treater or one-off consultation (if can be inferred)
- ALL page numbers where the practitioner is mentioned

INCLUDE ONLY:
- Medical providers (doctors, specialists, nurses)
- Return to work specialists
- Rehabilitation providers
- Psychologists and psychiatrists

DO NOT INCLUDE:
- Administrative staff
- Insurance personnel
- Non-medical consultants

NOTES:
- If details are not stated, mark as "Not stated" - do not infer
- Focus on completeness rather than perfect certainty
- Every extraction MUST include page numbers
- If practitioner mentioned on multiple pages, include ALL page numbers

OUTPUT:
Return a JSON object with "medical_practitioners" array containing practitioner objects.
'''

    def __init__(self, llm_service):
        super().__init__(
            llm_service=llm_service,
            agent_name="MedicalPractitionerAgent",
            prompt_template=self.SYSTEM_PROMPT
        )

    def get_response_model(self) -> type[MedicalPractitionerExtraction]:
        return MedicalPractitionerExtraction

    def build_prompt(
            self,
            document_text: str,
            page_dict: Dict[int, str],
            **kwargs
    ) -> str:
        """Build prompt for practitioner extraction"""
        page_info = "\n\n".join([
            f"=== PAGE {page_num} ===\n{content}"
            for page_num, content in sorted(page_dict.items())
        ])

        return f"""
Extract medical practitioner information from the following medical document.

DOCUMENT CONTENT:
{page_info}

Please extract all medical practitioners and their details following the format specified.
Ensure you include page numbers for every extraction.
"""