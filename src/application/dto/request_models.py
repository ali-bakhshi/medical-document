"""
Request models for API endpoints
"""
from pydantic import BaseModel, Field, validator
from typing import Optional, List
from datetime import datetime


class DocumentUploadRequest(BaseModel):
    """Request model for document upload"""
    claim_id: str = Field(..., description="Unique claim identifier")
    claim_type: str = Field(
        default="aware_ip",
        description="Type of claim: aware_ip, retail_tpd, retail_ip"
    )
    override_staff_sensitive: bool = Field(
        default=False,
        description="Override staff/sensitive claim restrictions (admin only)"
    )

    @validator("claim_type")
    def validate_claim_type(cls, v):
        """Validate claim type"""
        valid_types = ["aware_ip", "retail_tpd", "retail_ip"]
        if v not in valid_types:
            raise ValueError(f"claim_type must be one of {valid_types}")
        return v


class AdhocSummaryRequest(BaseModel):
    """Request model for adhoc medical summary (Requirement 1.01.03)"""
    claim_id: str = Field(..., description="Claim identifier")
    start_date: Optional[str] = Field(
        None,
        description="Start date for time-bound summary (dd/mm/yyyy)"
    )
    end_date: Optional[str] = Field(
        None,
        description="End date for time-bound summary (dd/mm/yyyy)"
    )
    include_all_documents: bool = Field(
        default=True,
        description="Include all documents or only within date range"
    )


class SummaryApprovalRequest(BaseModel):
    """Request model for approving summary (Requirement 1.06.02)"""
    extraction_file: str = Field(..., description="Name of extraction file")
    approved_sections: List[str] = Field(
        ...,
        description="List of sections approved for CAP note"
    )
    edits: Optional[dict] = Field(
        None,
        description="Any edits made to the summary"
    )
    consultant_notes: Optional[str] = Field(
        None,
        description="Additional notes from claims consultant"
    )