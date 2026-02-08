"""
Document Processing Service - Single Output Mode
- Always saves ONE output per claim (whether 1 or N documents)
- Schema remains identical regardless of document count
- NO intermediate per-document files when aggregating
"""
import json
import logging
import asyncio
from typing import Optional, List, Dict, Any, Union
from datetime import datetime
from enum import Enum

from ...infrastructure.ocr.ocr_interface import IOCRService
from ...infrastructure.storage.storage_interface import IStorageService
from ...infrastructure.llm.llm_interface import ILLMService
from .extraction_service import ExtractionService
from .claim_aggregation_service import ClaimAggregationService
from ...domain.entities import ClaimType
from ...domain.exceptions import InvalidDocumentException
from ..dto.response_models import ProcessingResult
from config.settings import get_settings

logger = logging.getLogger(__name__)


class DocumentType(str, Enum):
    """Medical document types"""
    GP_REPORT = "gp_report"
    SPECIALIST_REPORT = "specialist_report"
    PATHOLOGY_REPORT = "pathology_report"
    IMAGING_REPORT = "imaging_report"
    MEDICAL_CERTIFICATE = "medical_certificate"
    HOSPITAL_DISCHARGE = "hospital_discharge"
    QUESTIONNAIRE = "questionnaire"
    PATIENT_NOTES = "patient_notes"
    OTHER = "other"


class DocumentProcessingService:
    """
    Document processing service with single output mode:
    - 1 document → 1 output file with same schema
    - N documents → 1 aggregated output file with same schema

    This ensures consistent output structure regardless of input count.
    """

    def __init__(
            self,
            ocr_service: IOCRService,
            storage_service: IStorageService,
            llm_service: ILLMService
    ):
        self.ocr_service = ocr_service
        self.storage_service = storage_service
        self.llm_service = llm_service
        self.settings = get_settings()
        self.extraction_service = ExtractionService(llm_service)
        self.aggregation_service = ClaimAggregationService()

        logger.info(f"✅ Initialized DocumentProcessingService (single output mode)")

    # ============================================================================
    # METHOD 1: Single Document Processing
    # ============================================================================

    async def process_document(
            self,
            file_content: bytes,
            file_name: str,
            document_type: DocumentType,
            claim_id: str,
            claim_type: ClaimType
    ) -> ProcessingResult:
        """
        Process a SINGLE document

        Output schema:
        {
          "claim_id": "CLAIM_12345",
          "documents_processed": [
            {"file_name": "gp_report.pdf", "extraction_date": "...", "document_type": "gp_report"}
          ],
          "merged_results": {
            "DocumentMetadataAgent": [...],
            "ClaimantDemographicsAgent": [...],
            ...all agents...
          }
        }
        """
        logger.info(f"🚀 Processing single document: {file_name}")

        try:
            # Step 1: Check if already processed
            blob_name = f"{claim_id}/{file_name}"
            if await self._is_already_processed(blob_name):
                logger.info(f"⏭️ Document already processed, skipping: {file_name}")
                return ProcessingResult(
                    success=True,
                    file_name=file_name,
                    claim_id=claim_id,
                    output_file=None,
                    extracted_data={},
                    message="Document already processed (skipped)"
                )

            # Step 2: Upload with metadata
            logger.info("Step 1/5: Uploading to blob storage...")
            await self._upload_with_metadata(
                blob_name=blob_name,
                file_content=file_content,
                document_type=document_type,
                claim_id=claim_id
            )

            # Step 3: OCR extraction
            logger.info("Step 2/5: Extracting text with OCR...")
            ocr_result = await self._extract_text(file_content, file_name)
            logger.info(f"✓ Extracted {len(ocr_result.page_dict)} pages")

            # Step 4: Agent extraction
            logger.info(f"Step 3/5: Running extraction with agents...")
            extracted_data = await self.extraction_service.extract_all(
                page_dict=ocr_result.page_dict,
                word_confidence_dict=ocr_result.word_confidence_dict,
                file_name=file_name,
                document_type=document_type.value
            )

            # Step 5: Validate schema
            logger.info("Step 4/5: Validating output schema...")
            validated_data = self._validate_output_schema(extracted_data)

            # Step 6: Save results with STANDARD schema (single document)
            logger.info("Step 5/5: Saving results...")
            output_file_name = await self._save_results_standard_schema(
                claim_id=claim_id,
                documents=[{
                    "file_name": file_name,
                    "document_type": document_type.value,
                    "extraction_date": datetime.utcnow().isoformat()
                }],
                merged_results=validated_data
            )

            # Step 7: Mark as processed
            await self._mark_as_processed(blob_name, output_file_name)

            logger.info(f"✅ Document processing completed: {file_name}")

            return ProcessingResult(
                success=True,
                file_name=file_name,
                claim_id=claim_id,
                output_file=output_file_name,
                extracted_data={
                    "claim_id": claim_id,
                    "documents_processed": [{
                        "file_name": file_name,
                        "document_type": document_type.value,
                        "extraction_date": datetime.utcnow().isoformat()
                    }],
                    "merged_results": validated_data
                },
                message="Processing completed successfully"
            )

        except Exception as e:
            logger.exception(f"❌ Document processing failed: {e}")
            return ProcessingResult(
                success=False,
                file_name=file_name,
                claim_id=claim_id,
                output_file=None,
                extracted_data={},
                message=f"Processing failed: {str(e)}"
            )

    async def process_multiple_documents(
            self,
            documents: List[Dict[str, Any]],
            claim_id: str,
            claim_type: ClaimType,
            aggregate_for_claim: bool = True
    ) -> ProcessingResult:
        """
        Process MULTIPLE documents and create ONE output file

        ALWAYS returns: ProcessingResult (single object)

        Output schema (same as single document):
        {
          "claim_id": "CLAIM_12345",
          "documents_processed": [
            {"file_name": "gp_report.pdf", "document_type": "gp_report", ...},
            {"file_name": "specialist.pdf", "document_type": "specialist_report", ...},
            {"file_name": "pathology.pdf", "document_type": "pathology_report", ...}
          ],
          "merged_results": {
            "DocumentMetadataAgent": [...],  // Merged from all documents
            "MedicalPractitionerAgent": [...],  // Deduplicated across docs
            ...all agents merged and deduplicated...
          }
        }

        Args:
            documents: List of documents to process
            claim_id: Claim identifier
            claim_type: Type of claim
            aggregate_for_claim: If False, still creates single output (always aggregates internally)

        Returns:
            Single ProcessingResult with aggregated data
        """
        logger.info(
            f"Processing {len(documents)} documents for claim {claim_id} "
            f"→ Single output file"
        )

        # Step 1: Process each document individually (in parallel)
        logger.info(f"Step 1: Processing {len(documents)} documents in parallel...")

        tasks = [
            self._process_document_for_aggregation(
                file_content=doc['file_content'],
                file_name=doc['file_name'],
                document_type=doc.get('document_type', DocumentType.OTHER),
                claim_id=claim_id,
                claim_type=claim_type
            )
            for doc in documents
        ]

        extraction_results = await asyncio.gather(*tasks, return_exceptions=False)

        # Filter successful results
        successful_extractions = [
            result for result in extraction_results
            if result is not None
        ]

        success_count = len(successful_extractions)
        logger.info(f"Step 1 complete: {success_count}/{len(documents)} documents processed")

        if not successful_extractions:
            logger.error("No documents were successfully processed")
            return ProcessingResult(
                success=False,
                file_name=f"{len(documents)} documents",
                claim_id=claim_id,
                output_file=None,
                extracted_data={},
                message=f"Failed to process any documents (0/{len(documents)})"
            )

        # Step 2: Aggregate all results into single output
        logger.info(f"Step 2: Aggregating {len(successful_extractions)} documents...")

        aggregated = await self.aggregation_service.aggregate_claim_documents(
            successful_extractions,
            claim_id
        )

        # Step 3: Save SINGLE aggregated output file with standard schema
        logger.info("Step 3: Saving single aggregated output file...")

        output_file = await self._save_results_standard_schema(
            claim_id=claim_id,
            documents=aggregated["documents_processed"],
            merged_results=aggregated["merged_results"]
        )

        logger.info(f"✅ Aggregation complete: {output_file}")

        return ProcessingResult(
            success=True,
            file_name=f"{len(successful_extractions)} documents",
            claim_id=claim_id,
            output_file=output_file,
            extracted_data={
                "claim_id": claim_id,
                "documents_processed": aggregated["documents_processed"],
                "merged_results": aggregated["merged_results"]
            },
            message=f"Processed {len(successful_extractions)}/{len(documents)} documents "
                    f"into single claim summary"
        )

    async def _process_document_for_aggregation(
            self,
            file_content: bytes,
            file_name: str,  # ← THIS SHOULD BE THE ACTUAL FILE NAME
            document_type: DocumentType,
            claim_id: str,
            claim_type: ClaimType
    ) -> Optional[Dict[str, Any]]:
        """
        Process a single document for aggregation
        """
        try:
            logger.info(f"Processing: {file_name}")  # ← LOG IT

            # Check if already processed
            blob_name = f"{claim_id}/{file_name}"
            if await self._is_already_processed(blob_name):
                logger.info(f"⏭️ Already processed: {file_name}")
                return None

            # Upload with metadata
            await self._upload_with_metadata(
                blob_name=blob_name,
                file_content=file_content,
                document_type=document_type,
                claim_id=claim_id
            )

            # OCR extraction
            ocr_result = await self._extract_text(file_content, file_name)

            # Agent extraction WITH file name
            logger.info(f"Extracting from: {file_name}")  # ← LOG BEFORE EXTRACTION

            extracted_data = await self.extraction_service.extract_all(
                page_dict=ocr_result.page_dict,
                word_confidence_dict=ocr_result.word_confidence_dict,
                file_name=file_name,
                document_type=document_type.value
            )

            # Validate schema
            validated_data = self._validate_output_schema(extracted_data)

            # Return extraction data (NOT saved yet)
            return {
                "file_name": file_name,
                "document_type": document_type.value,
                "extraction_date": datetime.utcnow().isoformat(),
                "results": validated_data
            }

        except Exception as e:
            logger.error(f"Failed to process {file_name}: {e}")
            return None

    async def _save_results_standard_schema(
            self,
            claim_id: str,
            documents: List[Dict[str, Any]],
            merged_results: Dict[str, Any]
    ) -> str:
        """
        Save results with STANDARD schema (same for 1 or N documents)

        Schema:
        {
          "claim_id": "CLAIM_12345",
          "processing_date": "2024-01-15T14:30:22.123456",
          "schema_version": "1.0",
          "documents_processed": [
            {
              "file_name": "gp_report.pdf",
              "document_type": "gp_report",
              "extraction_date": "2024-01-15T14:30:10.000000"
            },
            ...
          ],
          "merged_results": {
            "DocumentMetadataAgent": [...],
            "ClaimantDemographicsAgent": [...],
            ...all agents...
          }
        }
        """
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        output_file_name = f"{claim_id}_medical_summary_{timestamp}.json"

        output_data = {
            "claim_id": claim_id,
            "processing_date": datetime.utcnow().isoformat(),
            "schema_version": "1.0",
            "documents_processed": documents,
            "merged_results": merged_results
        }

        json_data = json.dumps(output_data, indent=2, ensure_ascii=False)

        await self.storage_service.upload_file(
            container_name=self.settings.output_container,
            file_name=output_file_name,
            data=json_data.encode('utf-8')
        )

        logger.info(f"✓ Saved: {output_file_name}")
        return output_file_name

    # ============================================================================
    # HELPER METHODS
    # ============================================================================

    async def _is_already_processed(self, blob_name: str) -> bool:
        """Check if document already processed using BLOB METADATA"""
        try:
            metadata = await self.storage_service.get_blob_metadata(
                container_name=self.settings.ingestion_container,
                file_name=blob_name
            )

            if metadata is None:
                return False

            is_processed = metadata.get('processed', 'false').lower() == 'true'
            return is_processed

        except Exception as e:
            logger.warning(f"Could not check processed status: {e}")
            return False

    async def _upload_with_metadata(
            self,
            blob_name: str,
            file_content: bytes,
            document_type: DocumentType,
            claim_id: str
    ) -> None:
        """Upload file with BLOB METADATA"""
        try:
            logger.info(f"Uploading: {blob_name} ({len(file_content)} bytes)")

            metadata = {
                'document_type': document_type.value,
                'claim_id': claim_id,
                'upload_date': datetime.utcnow().isoformat(),
                'processed': 'false'
            }

            success = await self.storage_service.upload_file(
                container_name=self.settings.ingestion_container,
                file_name=blob_name,
                data=file_content,
                metadata=metadata
            )

            if not success:
                raise InvalidDocumentException(f"Failed to upload to blob storage")

        except Exception as e:
            logger.error(f"Upload failed: {e}", exc_info=True)
            raise InvalidDocumentException(f"Upload failed: {str(e)}")

    async def _mark_as_processed(
            self,
            blob_name: str,
            output_file: str
    ) -> None:
        """Mark as processed by UPDATING BLOB METADATA"""
        try:
            existing_metadata = await self.storage_service.get_blob_metadata(
                container_name=self.settings.ingestion_container,
                file_name=blob_name
            )

            if existing_metadata is None:
                logger.warning(f"Could not get metadata for {blob_name}")
                return

            updated_metadata = {
                **existing_metadata,
                'processed': 'true',
                'processed_date': datetime.utcnow().isoformat(),
                'output_file': output_file
            }

            await self.storage_service.set_blob_metadata(
                container_name=self.settings.ingestion_container,
                file_name=blob_name,
                metadata=updated_metadata
            )

        except Exception as e:
            logger.error(f"Failed to mark as processed: {e}")

    async def _extract_text(self, file_content: bytes, file_name: str):
        """Extract text using OCR"""
        import os
        file_ext = os.path.splitext(file_name)[1]

        ocr_result = await self.ocr_service.analyze_document(
            file_content=file_content,
            file_extension=file_ext,
            pages_per_request=self.settings.pages_per_request
        )

        return ocr_result

    def _validate_output_schema(self, extracted_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and ensure consistent output schema"""
        expected_agents = [
            "DocumentMetadataAgent",
            "ClaimantDemographicsAgent",
            "MedicalPractitionerAgent",
            "DiagnosisAgent",
            "TreatmentAgent",
            "MedicationAgent",
            "PathologyAgent",
            "FunctionalLimitationsAgent",
            "RTWAgent",
            "BPSFactorsAgent",
            "MedicalHistoryAgent"
        ]

        validated = extracted_data.copy()

        for agent_name in expected_agents:
            if agent_name not in validated:
                logger.warning(f"Missing agent output: {agent_name}")
                validated[agent_name] = []

        return validated