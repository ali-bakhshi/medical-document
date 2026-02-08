"""
Dependency injection for FastAPI
"""
from functools import lru_cache
from fastapi import Depends

from ..infrastructure.ocr.document_intelligence import AzureDocumentIntelligence
from ..infrastructure.storage.blob_storage import AzureBlobStorage
from ..infrastructure.llm.azure_openai_client import AzureOpenAIClient
from ..application.services.document_processing_service import (
    DocumentProcessingService
)


@lru_cache()
def get_ocr_service():
    """Get OCR service instance"""
    return AzureDocumentIntelligence()


@lru_cache()
def get_storage_service():
    """Get storage service instance"""
    return AzureBlobStorage()


@lru_cache()
def get_llm_service():
    """Get LLM service instance"""
    return AzureOpenAIClient()


def get_document_processing_service(
    ocr_service=Depends(get_ocr_service),
    storage_service=Depends(get_storage_service),
    llm_service=Depends(get_llm_service)
) -> DocumentProcessingService:
    """Get document processing service with injected dependencies"""
    return DocumentProcessingService(
        ocr_service=ocr_service,
        storage_service=storage_service,
        llm_service=llm_service
    )