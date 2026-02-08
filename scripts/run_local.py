# scripts/run_local.py
"""
Local development script for testing the extraction pipeline

This script allows you to:
1. Test document processing locally without API
2. Process documents from local filesystem or blob storage
3. Generate extraction reports
4. Validate agent outputs
"""
import asyncio
import sys
import os
from pathlib import Path
import json
from typing import Optional
import argparse

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.infrastructure.ocr.document_intelligence import AzureDocumentIntelligence
from src.infrastructure.storage.blob_storage import AzureBlobStorage
from src.infrastructure.llm.azure_openai_client import AzureOpenAIClient
from src.application.services.document_processing_service import DocumentProcessingService
from src.application.services.extraction_service import ExtractionService
from src.application.services.summarization_service import SummarizationService
from src.domain.entities import ClaimType
from config.logging_config import setup_logging
from config.settings import get_settings

import logging


def setup_local_logging():
    """Setup logging for local development"""
    log_dir = project_root / "logs"
    log_dir.mkdir(exist_ok=True)

    setup_logging(
        log_level="INFO",
        log_file=str(log_dir / "local_run.log")
    )


async def process_local_file(
        file_path: Path,
        claim_id: str,
        claim_type: str = "aware_ip",
        output_dir: Optional[Path] = None
):
    """
    Process a local file through the extraction pipeline

    Args:
        file_path: Path to PDF or document file
        claim_id: Claim identifier
        claim_type: Type of claim
        output_dir: Directory to save output (default: ./output)
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Processing local file: {file_path}")

    # Validate file exists
    if not file_path.exists():
        logger.error(f"File not found: {file_path}")
        return

    # Setup output directory
    if output_dir is None:
        output_dir = project_root / "output"
    output_dir.mkdir(exist_ok=True)

    try:
        # Read file
        file_content = file_path.read_bytes()
        logger.info(f"File size: {len(file_content)} bytes")

        # Initialize services
        ocr_service = AzureDocumentIntelligence()
        storage_service = AzureBlobStorage()
        llm_service = AzureOpenAIClient()

        # Create processing service
        processing_service = DocumentProcessingService(
            ocr_service=ocr_service,
            storage_service=storage_service,
            llm_service=llm_service
        )

        # Process document
        logger.info("Starting document processing...")
        result = await processing_service.process_document(
            file_content=file_content,
            file_name=file_path.name,
            claim_id=claim_id,
            claim_type=ClaimType(claim_type)
        )

        # Save results
        if result.success:
            output_file = output_dir / f"{claim_id}_{file_path.stem}_extraction.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(result.extracted_data, f, indent=2, ensure_ascii=False)

            logger.info(f"✓ Processing successful!")
            logger.info(f"✓ Results saved to: {output_file}")

            # Generate summary
            summary_service = SummarizationService(llm_service)
            summary = await summary_service.generate_medical_summary(
                result.extracted_data,
                claimant_name=claim_id
            )

            summary_file = output_dir / f"{claim_id}_{file_path.stem}_summary.txt"
            summary_file.write_text(summary, encoding='utf-8')
            logger.info(f"✓ Summary saved to: {summary_file}")

            # Print summary preview
            print("\n" + "=" * 80)
            print("EXTRACTION SUMMARY")
            print("=" * 80)
            print(summary[:1000] + "..." if len(summary) > 1000 else summary)
            print("=" * 80 + "\n")

        else:
            logger.error(f"✗ Processing failed: {result.message}")

    except Exception as e:
        logger.exception(f"Error processing file: {e}")


async def process_from_blob(
        container_name: str,
        blob_name: str,
        claim_id: str,
        claim_type: str = "aware_ip",
        output_dir: Optional[Path] = None
):
    """
    Process a file from Azure Blob Storage

    Args:
        container_name: Blob container name
        blob_name: Name of blob to process
        claim_id: Claim identifier
        claim_type: Type of claim
        output_dir: Directory to save output
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Processing blob: {container_name}/{blob_name}")

    try:
        # Initialize services
        storage_service = AzureBlobStorage()

        # Download file from blob
        file_content = await storage_service.download_file(
            container_name=container_name,
            file_name=blob_name
        )

        logger.info(f"Downloaded {len(file_content)} bytes")

        # Save to temp file and process
        temp_file = Path(f"/tmp/{blob_name}")
        temp_file.write_bytes(file_content)

        await process_local_file(
            file_path=temp_file,
            claim_id=claim_id,
            claim_type=claim_type,
            output_dir=output_dir
        )

        # Cleanup
        if temp_file.exists():
            temp_file.unlink()

    except Exception as e:
        logger.exception(f"Error processing blob: {e}")


async def test_single_agent(
        agent_name: str,
        file_path: Path
):
    """
    Test a single agent with a local file

    Args:
        agent_name: Name of agent to test
        file_path: Path to test file
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Testing agent: {agent_name}")

    # Map agent names to classes
    agent_map = {
        "demographics": "ClaimantDemographicsAgent",
        "practitioner": "MedicalPractitionerAgent",
        "diagnosis": "DiagnosisAgent",
        "medication": "MedicationAgent",
        "treatment": "TreatmentAgent",
        "pathology": "PathologyAgent",
        "functional": "FunctionalLimitationsAgent",
        "rtw": "RTWAgent",
        "bps": "BPSFactorsAgent",
        "history": "MedicalHistoryAgent",
        "metadata": "DocumentMetadataAgent"
    }

    if agent_name not in agent_map:
        logger.error(f"Unknown agent: {agent_name}")
        logger.info(f"Available agents: {', '.join(agent_map.keys())}")
        return

    try:
        # Read file
        file_content = file_path.read_bytes()

        # Initialize services
        ocr_service = AzureDocumentIntelligence()
        llm_service = AzureOpenAIClient()

        # Extract text
        logger.info("Extracting text with OCR...")
        ocr_result = await ocr_service.analyze_document(
            file_content=file_content,
            file_extension=file_path.suffix
        )

        logger.info(f"Extracted {len(ocr_result.page_dict)} pages")

        # Initialize specific agent
        from importlib import import_module
        agent_class_name = agent_map[agent_name]
        module_name = f"src.agents.extraction_agents.{agent_name}_agent"

        module = import_module(module_name)
        agent_class = getattr(module, agent_class_name)
        agent = agent_class(llm_service)

        # Run agent
        logger.info(f"Running {agent_class_name}...")
        result = await agent.extract(
            document_text="\n".join(ocr_result.page_dict.values()),
            page_dict=ocr_result.page_dict,
            word_confidence_dict=ocr_result.word_confidence_dict
        )

        # Display results
        if result.success:
            print("\n" + "=" * 80)
            print(f"AGENT: {agent_class_name}")
            print(f"Confidence: {result.confidence:.2%}")
            print("=" * 80)
            print(json.dumps(result.data.dict(), indent=2, ensure_ascii=False))
            print("=" * 80 + "\n")
        else:
            logger.error(f"Agent failed: {result.error_message}")

    except Exception as e:
        logger.exception(f"Error testing agent: {e}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Local development tool for medical document extraction"
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Process file command
    process_parser = subparsers.add_parser('process', help='Process a document file')
    process_parser.add_argument('file', type=Path, help='Path to document file')
    process_parser.add_argument('--claim-id', required=True, help='Claim ID')
    process_parser.add_argument(
        '--claim-type',
        default='aware_ip',
        choices=['aware_ip', 'retail_tpd', 'retail_ip'],
        help='Type of claim'
    )
    process_parser.add_argument(
        '--output',
        type=Path,
        help='Output directory (default: ./output)'
    )

    # Process from blob command
    blob_parser = subparsers.add_parser('blob', help='Process file from blob storage')
    blob_parser.add_argument('container', help='Container name')
    blob_parser.add_argument('blob', help='Blob name')
    blob_parser.add_argument('--claim-id', required=True, help='Claim ID')
    blob_parser.add_argument(
        '--claim-type',
        default='aware_ip',
        choices=['aware_ip', 'retail_tpd', 'retail_ip'],
        help='Type of claim'
    )
    blob_parser.add_argument(
        '--output',
        type=Path,
        help='Output directory (default: ./output)'
    )

    # Test agent command
    test_parser = subparsers.add_parser('test-agent', help='Test a single agent')
    test_parser.add_argument(
        'agent',
        choices=[
            'demographics', 'practitioner', 'diagnosis', 'medication',
            'treatment', 'pathology', 'functional', 'rtw', 'bps',
            'history', 'metadata'
        ],
        help='Agent to test'
    )
    test_parser.add_argument('file', type=Path, help='Path to test document')

    args = parser.parse_args()

    # Setup logging
    setup_local_logging()

    # Run command
    if args.command == 'process':
        asyncio.run(process_local_file(
            file_path=args.file,
            claim_id=args.claim_id,
            claim_type=args.claim_type,
            output_dir=args.output
        ))
    elif args.command == 'blob':
        asyncio.run(process_from_blob(
            container_name=args.container,
            blob_name=args.blob,
            claim_id=args.claim_id,
            claim_type=args.claim_type,
            output_dir=args.output
        ))
    elif args.command == 'test-agent':
        asyncio.run(test_single_agent(
            agent_name=args.agent,
            file_path=args.file
        ))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

"""
USAGE EXAMPLES:

1. Process a local PDF file:
   python scripts/run_local.py process documents/sample.pdf --claim-id CLAIM_123

2. Process file from blob storage:
   python scripts/run_local.py blob files sample.pdf --claim-id CLAIM_123

3. Test a specific agent:
   python scripts/run_local.py test-agent diagnosis documents/sample.pdf

4. Process with custom output directory:
   python scripts/run_local.py process documents/sample.pdf --claim-id CLAIM_123 --output ./results

5. Process different claim type:
   python scripts/run_local.py process documents/sample.pdf --claim-id CLAIM_123 --claim-type retail_tpd
"""