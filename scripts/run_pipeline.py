'''
Example script to run the extraction pipeline locally
'''
import asyncio
from pathlib import Path

from src.infrastructure.ocr.document_intelligence import AzureDocumentIntelligence
from src.infrastructure.storage.blob_storage import AzureBlobStorage
from src.infrastructure.llm.azure_openai_client import AzureOpenAIClient
from src.application.services.document_processing_service import (
    DocumentProcessingService
)
from src.domain.entities import ClaimType
from config.logging_config import setup_logging


async def main():
    '''Run extraction pipeline'''
    # Setup logging
    setup_logging(log_level="INFO")

    # Initialize services
    ocr_service = AzureDocumentIntelligence()
    storage_service = AzureBlobStorage()
    llm_service = AzureOpenAIClient()

    # Create processing service
    service = DocumentProcessingService(
        ocr_service=ocr_service,
        storage_service=storage_service,
        llm_service=llm_service
    )

    # Read test document
    test_file = Path("test_documents/sample.pdf")
    file_content = test_file.read_bytes()

    # Process document
    result = await service.process_document(
        file_content=file_content,
        file_name=test_file.name,
        claim_id="TEST_CLAIM_001",
        claim_type=ClaimType.AWARE_IP
    )

    # Print results
    print(f"Processing success: {result.success}")
    print(f"Output file: {result.output_file}")
    print(f"Extracted data: {result.extracted_data}")


if __name__ == "__main__":
    asyncio.run(main())