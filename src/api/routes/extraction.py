"""
Extraction result retrieval endpoints
"""
import logging
import json
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from ..dependencies import get_storage_service
from ...infrastructure.storage.storage_interface import IStorageService
from config.settings import get_settings

logger = logging.getLogger(__name__)
router = APIRouter()


class FileListResponse(BaseModel):
    """Response with list of files"""
    files: List[str]


class ExtractionResponse(BaseModel):
    """Response with extraction data"""
    file_name: str
    content: dict


@router.get("/extractions", response_model=FileListResponse)
async def list_extractions(
        storage_service: IStorageService = Depends(get_storage_service)
):
    """List all extraction result files"""
    settings = get_settings()

    try:
        files = await storage_service.list_files(
            container_name=settings.output_container
        )
        return FileListResponse(files=files)
    except Exception as e:
        logger.error(f"Error listing files: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/extractions/{file_name}", response_model=ExtractionResponse)
async def get_extraction(
        file_name: str,
        storage_service: IStorageService = Depends(get_storage_service)
):
    """Get extraction results for a specific file"""
    settings = get_settings()

    try:
        # Check if file exists
        exists = await storage_service.file_exists(
            container_name=settings.output_container,
            file_name=file_name
        )

        if not exists:
            raise HTTPException(status_code=404, detail="File not found")

        # Download file
        content_bytes = await storage_service.download_file(
            container_name=settings.output_container,
            file_name=file_name
        )

        # Parse JSON
        content = json.loads(content_bytes.decode('utf-8'))

        return ExtractionResponse(
            file_name=file_name,
            content=content
        )

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Invalid JSON in extraction file"
        )
    except Exception as e:
        logger.error(f"Error retrieving extraction: {e}")
        raise HTTPException(status_code=500, detail=str(e))