"""
FastAPI application entry point
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging

from .routes import health, upload, extraction
from .middleware.error_handler import add_exception_handlers
from .middleware.logging_middleware import LoggingMiddleware
from config.logging_config import setup_logging
from config.settings import get_settings

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)

# Get settings
settings = get_settings()

# Create FastAPI app
app = FastAPI(
    title="Medical Document Summarization API",
    description="AI-powered medical document extraction and summarization",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"]
)

# Add custom middleware
app.add_middleware(LoggingMiddleware)

# Add exception handlers
add_exception_handlers(app)

# Include routers
app.include_router(health.router, prefix="/health", tags=["Health"])
app.include_router(upload.router, prefix="/api/v1", tags=["Upload"])
app.include_router(extraction.router, prefix="/api/v1", tags=["Extraction"])


@app.on_event("startup")
async def startup_event():
    """Application startup"""
    logger.info("Medical Document Summarization API starting up...")
    logger.info(f"Environment: {settings.azure_openai_endpoint}")


@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown"""
    logger.info("Medical Document Summarization API shutting down...")