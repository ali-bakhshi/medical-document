"""
Document Metadata Agent - Extracts document classification and metadata
Implements Requirement 1.03.01
"""
from typing import Optional, Dict
from pydantic import BaseModel, Field

from ..base_agent import BaseAgent
from config.prompts import AgentPrompts


class QualityAssessment(BaseModel):
    """Document quality assessment"""
    legibility: str = Field(default="clear", description="clear | partially_legible | poor")
    completeness: str = Field(default="complete", description="complete | partial | incomplete")
    relevance_to_claim: str = Field(default="high", description="high | moderate | tangential")


class DocumentIdentifiers(BaseModel):
    """Document identifying information"""
    has_letterhead: bool = Field(default=False)
    institution_name: Optional[str] = Field(default=None)
    reference_number: Optional[str] = Field(default=None)


class DocumentMetadataExtraction(BaseModel):
    """Extracted document metadata"""
    document_type: str = Field(description="Type of medical document")
    document_subtype: Optional[str] = Field(default=None)
    report_date: Optional[str] = Field(default=None, description="dd/mm/yyyy format")
    author_provider: Optional[str] = Field(default=None)
    recipient: Optional[str] = Field(default=None)
    page_count: int = Field(description="Total number of pages")
    quality_assessment: QualityAssessment = Field(default_factory=QualityAssessment)
    document_identifiers: DocumentIdentifiers = Field(default_factory=DocumentIdentifiers)


class DocumentMetadataAgent(BaseAgent[DocumentMetadataExtraction]):
    """Agent responsible for extracting document metadata"""

    def __init__(self, llm_service):
        super().__init__(
            llm_service=llm_service,
            agent_name="DocumentMetadataAgent",
            prompt_template=AgentPrompts.DOCUMENT_METADATA
        )

    def get_response_model(self) -> type[DocumentMetadataExtraction]:
        return DocumentMetadataExtraction

    def build_prompt(self, document_text: str, page_dict: Dict[int, str], **kwargs) -> str:
        page_info = "\n\n".join([
            f"=== PAGE {page_num} ===\n{content}"
            for page_num, content in sorted(page_dict.items())
        ])
        return f"""
Extract document metadata and classification from the following medical document.

DOCUMENT CONTENT:
{page_info}

Total pages in document: {len(page_dict)}

Please extract document metadata following the format specified.
"""