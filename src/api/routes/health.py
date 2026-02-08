"""
Health check endpoints
"""
from fastapi import APIRouter, Depends
from pydantic import BaseModel

from ..dependencies import (
    get_ocr_service,
    get_storage_service,
    get_llm_service
)

router = APIRouter()


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    services: dict


@router.get("/", response_model=HealthResponse)
async def health_check():
    """Basic health check"""
    return HealthResponse(
        status="healthy",
        services={}
    )


@router.get("/detailed", response_model=HealthResponse)
async def detailed_health_check(
        ocr_service=Depends(get_ocr_service),
        storage_service=Depends(get_storage_service),
        llm_service=Depends(get_llm_service)
):
    """Detailed health check with service status"""
    services = {
        "ocr": "healthy",
        "storage": "healthy",
        "llm": "healthy"
    }

    # TODO: Add actual service health checks

    return HealthResponse(
        status="healthy",
        services=services
    )