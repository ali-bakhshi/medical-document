"""
Integration tests for document processing pipeline
"""
import pytest
from unittest.mock import Mock, AsyncMock

from src.application.services.document_processing_service import (
    DocumentProcessingService
)
from src.domain.entities import ClaimType


@pytest.mark.asyncio
async def test_full_document_processing_pipeline(
        mock_ocr_service,
        mock_storage_service,
        mock_llm_service
):
    """Test complete document processing pipeline"""
    # Create service
    service = DocumentProcessingService(
        ocr_service=mock_ocr_service,
        storage_service=mock_storage_service,
        llm_service=mock_llm_service
    )

    # Process document
    result = await service.process_document(
        file_content=b"test content",
        file_name="test.pdf",
        claim_id="CLAIM_123",
        claim_type=ClaimType.AWARE_IP
    )

    # Verify pipeline steps
    assert result.success
    assert result.file_name == "test.pdf"
    assert result.claim_id == "CLAIM_123"

    # Verify services were called
    mock_storage_service.upload_file.assert_called()
    mock_ocr_service.analyze_document.assert_called_once()