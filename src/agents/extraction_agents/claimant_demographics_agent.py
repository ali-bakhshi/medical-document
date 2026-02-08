"""
Claimant Demographics Agent - Extracts claimant personal information
Implements Requirement 1.03.02

UPDATED: Now supports grouped page references by file name
"""
import logging
from typing import List, Optional, Dict, Union
from pydantic import BaseModel, Field, validator

from ..base_agent import BaseAgent
from config.prompts import AgentPrompts

logger = logging.getLogger(__name__)


class PageReferenceModel(BaseModel):
    """
    Page reference model - supports both single page and multiple pages

    Examples:
        {"file_name": "doc.pdf", "page_number": 5}
        {"file_name": "doc.pdf", "page_number": [1, 3, 5]}
    """
    file_name: str = Field(description="Name of the document file")
    page_number: Union[int, List[int]] = Field(
        description="Page number (int) or page numbers (list of ints)"
    )

    class Config:
        schema_extra = {
            "examples": [
                {"file_name": "report.pdf", "page_number": 1},
                {"file_name": "report.pdf", "page_number": [1, 3, 5]}
            ]
        }


class ClaimantDemographicsExtraction(BaseModel):
    """
    Extracted claimant demographics with grouped page references

    UPDATED: page_references now grouped by file_name
    """
    name: Optional[str] = Field(
        default=None,
        description="Full name of claimant"
    )
    date_of_birth: Optional[str] = Field(
        default=None,
        description="Date of birth in dd/mm/yyyy format"
    )
    height_cm: Optional[float] = Field(
        default=None,
        description="Height in centimeters"
    )
    weight_kg: Optional[float] = Field(
        default=None,
        description="Weight in kilograms"
    )
    original_claim_condition: Optional[str] = Field(
        default=None,
        description="Primary condition claimed for"
    )
    diagnosis_date: Optional[str] = Field(
        default=None,
        description="Date of diagnosis in dd/mm/yyyy format"
    )
    page_references: List[PageReferenceModel] = Field(
        default_factory=list,
        description="Page references grouped by file name"
    )

    @validator('page_references', pre=True)
    def convert_and_group_page_references(cls, v, values):
        """
        Convert and group page references
        CRITICAL: Use _file_name from context if LLM doesn't provide it
        """
        if not v:
            return []

        # Get file name from context (passed by base_agent)
        file_name = values.get('_file_name', 'unknown.pdf')

        logger.debug(f"Validator: file_name from context = {file_name}")

        # Handle old format: [1, 2, 3]
        if isinstance(v, list) and v and isinstance(v[0], int):
            sorted_pages = sorted(set(v))

            if len(sorted_pages) == 1:
                return [{'file_name': file_name, 'page_number': sorted_pages[0]}]
            return [{'file_name': file_name, 'page_number': sorted_pages}]

        # Handle dict format
        if isinstance(v, list) and v and isinstance(v[0], dict):
            # Group by file_name
            by_file = {}
            for ref in v:
                # Use file_name from ref, or fall back to context
                fn = ref.get('file_name') or file_name

                # Fix "None" or empty file names
                if not fn or fn in ['None', 'null', '']:
                    fn = file_name

                page_number = ref.get('page_number')

                if fn not in by_file:
                    by_file[fn] = []

                # Handle both int and list
                if isinstance(page_number, list):
                    by_file[fn].extend(page_number)
                elif isinstance(page_number, int):
                    by_file[fn].append(page_number)

            # Create grouped references
            grouped = []
            for fn in sorted(by_file.keys()):
                pages = by_file[fn]
                unique_pages = sorted(set(pages))

                if len(unique_pages) == 1:
                    grouped.append({
                        'file_name': fn,
                        'page_number': unique_pages[0]
                    })
                else:
                    grouped.append({
                        'file_name': fn,
                        'page_number': unique_pages
                    })

            return grouped

        return v

class ClaimantDemographicsAgent(BaseAgent[ClaimantDemographicsExtraction]):
    """
    Agent responsible for extracting claimant demographic information

    UPDATED: Now includes file_name context and grouped page references
    """

    def __init__(self, llm_service):
        super().__init__(
            llm_service=llm_service,
            agent_name="ClaimantDemographicsAgent",
            prompt_template=AgentPrompts.CLAIMANT_DEMOGRAPHICS
        )

    def get_response_model(self) -> type[ClaimantDemographicsExtraction]:
        return ClaimantDemographicsExtraction

    def build_prompt(
        self,
        document_text: str,
        page_dict: Dict[int, str],
        file_name: str = None,  # ← NEW: Accept file_name
        **kwargs
    ) -> str:
        """
        Build prompt for demographics extraction

        Args:
            document_text: Full document text
            page_dict: Dictionary mapping page numbers to content
            file_name: Name of the file being processed
            **kwargs: Additional arguments

        Returns:
            Formatted prompt string
        """
        # Include file name in page headers
        page_info_parts = []
        for page_num, content in sorted(page_dict.items()):
            header = f"=== FILE: {file_name} | PAGE {page_num} ==="
            page_info_parts.append(f"{header}\n{content}")

        page_info = "\n\n".join(page_info_parts)

        return f"""
Extract claimant demographic information from the following medical document.

DOCUMENT: {file_name}
TOTAL PAGES: {len(page_dict)}

DOCUMENT CONTENT:
{page_info}

IMPORTANT - PAGE REFERENCES FORMAT:
When providing page_references, you MUST group pages by file_name:

CORRECT FORMAT:
{{
  "name": "John Smith",
  "date_of_birth": "01/01/1980",
  "page_references": [
    {{"file_name": "{file_name}", "page_number": [1, 3, 5]}}
  ]
}}

If information spans multiple pages in this document, list all page numbers in the array.
If information is only on one page, use a single integer: "page_number": 5

RULES:
- Use file_name: "{file_name}" for all page references
- Group all pages from this document into ONE page_reference entry
- Keep page numbers sorted
- Include page_number for EVERY field you extract

Please extract all demographic information following the format specified.
"""