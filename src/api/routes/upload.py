"""
Updated upload endpoint - Single output mode
Always returns ONE file per claim, regardless of document count
"""
import logging
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException
from pydantic import BaseModel

from ..dependencies import get_document_processing_service
from ...application.services.document_processing_service import (
    DocumentProcessingService,
    DocumentType
)
from ...domain.entities import ClaimType

logger = logging.getLogger(__name__)
router = APIRouter()


class UploadResponse(BaseModel):
    """Upload response"""
    success: bool
    message: str
    claim_id: str
    output_file: Optional[str]
    documents_processed: int
    results: dict


@router.post("/upload/multiple", response_model=UploadResponse)
async def upload_multiple_documents(
        files: List[UploadFile] = File(..., description="Medical documents to process"),
        claim_id: str = Form(..., description="Claim identifier"),
        document_types: Optional[str] = Form(
            default=None,
            description="Optional: comma-separated document types matching file order"
        ),
        claim_type: Optional[str] = Form(
            default="aware_ip",
            description="Type of claim (optional, defaults to aware_ip)"
        ),
        service: DocumentProcessingService = Depends(get_document_processing_service)
):
    """
    Upload and process medical documents for a claim

    ✅ ALWAYS returns ONE output file per claim
    ✅ Schema identical whether uploading 1 or N documents

    Args:
        files: Medical documents to process (1 or more)
        claim_id: Claim identifier
        document_types: Optional - comma-separated types (auto-detects if omitted)
        claim_type: Type of claim (optional, defaults to aware_ip)

    Returns:
        Single UploadResponse with unified output

    Response schema:
    {
      "success": true,
      "message": "Processed 3 documents into single claim summary",
      "claim_id": "CLAIM_12345",
      "output_file": "CLAIM_12345_medical_summary_20240115_143022.json",
      "documents_processed": 3,
      "results": {
        "claim_id": "CLAIM_12345",
        "processing_date": "2024-01-15T14:30:22.123456",
        "documents_processed": [...],
        "merged_results": {...}
      }
    }
    """
    logger.info(f"📥 Received {len(files)} files for claim {claim_id}")

    # Validate claim type
    try:
        claim_type_enum = ClaimType(claim_type)
        logger.info(f"Using claim type: {claim_type_enum.value}")
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid claim type: {claim_type}. "
                   f"Must be one of: aware_ip, retail_tpd, retail_ip"
        )

    # Parse document types if provided, otherwise auto-detect
    if document_types:
        doc_types_list = [dt.strip() for dt in document_types.split(',')]
        if len(doc_types_list) != len(files):
            raise HTTPException(
                status_code=400,
                detail=f"Document types count ({len(doc_types_list)}) "
                       f"must match files count ({len(files)})"
            )

        try:
            doc_types_enum = [DocumentType(dt) for dt in doc_types_list]
        except ValueError:
            valid_types = [dt.value for dt in DocumentType]
            raise HTTPException(
                status_code=400,
                detail=f"Invalid document type. Valid: {', '.join(valid_types)}"
            )
    else:
        # Auto-detect document types
        logger.info("Auto-detecting document types...")
        doc_types_enum = []
        for file in files:
            detected_type = _auto_detect_document_type(file.filename)
            doc_types_enum.append(detected_type)
            logger.info(f"  {file.filename} → {detected_type.value}")

    # Prepare documents for processing
    documents = []
    for file, doc_type in zip(files, doc_types_enum):
        try:
            # Read file content
            content = await file.read()

            # Validate file size (max 50MB)
            if len(content) > 50 * 1024 * 1024:
                logger.warning(f"File {file.filename} too large, skipping")
                continue

            # Validate file type
            if not file.filename.lower().endswith(('.pdf', '.docx', '.doc')):
                logger.warning(f"Unsupported file type: {file.filename}, skipping")
                continue

            documents.append({
                'file_content': content,
                'file_name': file.filename,
                'document_type': doc_type
            })

        except Exception as e:
            logger.error(f"Error reading file {file.filename}: {e}")

    if not documents:
        raise HTTPException(
            status_code=400,
            detail="No valid documents to process"
        )

    # Process all documents → Single output
    logger.info(f"⚡ Processing {len(documents)} documents → Single output file")

    result = await service.process_multiple_documents(
        documents=documents,
        claim_id=claim_id,
        claim_type=claim_type_enum
    )

    # Always returns ProcessingResult (single object)
    return UploadResponse(
        success=result.success,
        message=result.message,
        claim_id=claim_id,
        output_file=result.output_file,
        documents_processed=len(documents),
        results=result.extracted_data
    )


@router.post("/upload/single", response_model=UploadResponse)
async def upload_single_document(
        file: UploadFile = File(...),
        claim_id: str = Form(...),
        document_type: str = Form(..., description="Type of medical document"),
        claim_type: str = Form(
            default="aware_ip",
            description="Type of claim (optional)"
        ),
        service: DocumentProcessingService = Depends(get_document_processing_service)
):
    """
    Upload and process a single medical document

    ✅ Uses identical schema as multiple documents endpoint

    Response schema:
    {
      "success": true,
      "message": "Processed 1 document into claim summary",
      "claim_id": "CLAIM_12345",
      "output_file": "CLAIM_12345_medical_summary_20240115_143022.json",
      "documents_processed": 1,
      "results": {
        "claim_id": "CLAIM_12345",
        "processing_date": "2024-01-15T14:30:22.123456",
        "documents_processed": [...],
        "merged_results": {...}
      }
    }
    """
    logger.info(f"📥 Processing single file: {file.filename}")

    # Validate inputs
    try:
        claim_type_enum = ClaimType(claim_type)
        doc_type_enum = DocumentType(document_type)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Read file
    content = await file.read()

    # Validate file
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 50MB)")

    if not file.filename.lower().endswith(('.pdf', '.docx', '.doc')):
        raise HTTPException(status_code=400, detail="Unsupported file type")

    # Process document
    result = await service.process_document(
        file_content=content,
        file_name=file.filename,
        document_type=doc_type_enum,
        claim_id=claim_id,
        claim_type=claim_type_enum
    )

    return UploadResponse(
        success=result.success,
        message=result.message,
        claim_id=claim_id,
        output_file=result.output_file,
        documents_processed=1,
        results=result.extracted_data
    )


def _auto_detect_document_type(filename: str) -> DocumentType:
    """Auto-detect document type from filename"""
    name_lower = filename.lower()

    patterns = {
        DocumentType.GP_REPORT: ['gp', 'general practitioner', 'gp_report'],
        DocumentType.SPECIALIST_REPORT: [
            'specialist', 'consultant', 'ortho', 'cardio', 'specialist_report'
        ],
        DocumentType.PATHOLOGY_REPORT: [
            'pathology', 'blood', 'labs', 'test', 'pathology_report'
        ],
        DocumentType.IMAGING_REPORT: [
            'imaging', 'x-ray', 'mri', 'ultrasound', 'ct', 'imaging_report'
        ],
        DocumentType.MEDICAL_CERTIFICATE: [
            'certificate', 'medical cert', 'cert', 'medical_certificate'
        ],
        DocumentType.HOSPITAL_DISCHARGE: [
            'discharge', 'hospital', 'hospital_discharge'
        ],
        DocumentType.QUESTIONNAIRE: ['questionnaire', 'form', 'questionnaire'],
        DocumentType.PATIENT_NOTES: [
            'notes', 'patient', 'handwritten', 'patient_notes'
        ],
    }

    for doc_type, keywords in patterns.items():
        if any(kw in name_lower for kw in keywords):
            logger.debug(f"Auto-detected {filename} as {doc_type.value}")
            return doc_type

    logger.debug(f"Could not auto-detect {filename}, using OTHER")
    return DocumentType.OTHER


@router.get("/claim/{claim_id}/documents", response_model=dict)
async def list_claim_documents(
        claim_id: str,
        service: DocumentProcessingService = Depends(get_document_processing_service)
):
    """
    List all documents/outputs for a claim

    Args:
        claim_id: Claim identifier

    Returns:
        Claim summary information
    """
    try:
        files = await service.storage_service.list_files(
            container_name=service.settings.output_container,
            prefix=claim_id
        )

        return {
            "claim_id": claim_id,
            "total_outputs": len(files),
            "outputs": files,
            "note": "Single output file per claim (whether 1 or N documents)"
        }

    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))