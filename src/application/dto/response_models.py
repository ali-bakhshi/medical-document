"""
Data Transfer Objects for API responses
"""
from pydantic import BaseModel
from typing import Optional, Dict, Any


class ProcessingResult(BaseModel):
    """Result of document processing"""
    success: bool
    file_name: str
    claim_id: str
    output_file: Optional[str]
    extracted_data: Dict[str, Any]
    message: str