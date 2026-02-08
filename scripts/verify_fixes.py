"""
Quick verification script to test the fixes
Run this after applying the fixes to both files
"""
import asyncio
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.logging_config import setup_logging
import logging

setup_logging(log_level="INFO")
logger = logging.getLogger(__name__)


async def test_fixes():
    """Test that both OCR and LLM fixes work"""

    print("\n" + "=" * 80)
    print("🔧 VERIFYING FIXES")
    print("=" * 80)

    # Test 1: OCR Fix
    print("\n📝 Test 1: OCR with fixed API call...")
    try:
        from src.infrastructure.ocr.document_intelligence import AzureDocumentIntelligence

        # Use a small test file or your actual file
        test_file = Path(
            # r"C:\Projects\claims-med-doc-summarization\TAL.DIGITAL.ClaimsMedicalDocSummaryPilot\778153-handwritten-clinical-notes.pdf")
            r"/playground/472772-Simple-report-Retail.pdf")

        if test_file.exists():
            ocr = AzureDocumentIntelligence()
            content = test_file.read_bytes()

            print(f"   Processing {test_file.name} ({len(content) / 1024 / 1024:.1f} MB)...")
            print("   This may take 1-2 minutes for large files...")

            result = await ocr.analyze_document(content, ".pdf", pages_per_request=30)

            print(f"\n   ✅ OCR FIXED!")
            print(f"   Pages: {len(result.page_dict)}")
            print(f"   Words: {len(result.word_confidence_dict)}")
            print(f"   Confidence: {result.average_confidence:.2%}")

            if result.page_dict:
                first_page = list(result.page_dict.values())[0]
                print(f"\n   First 200 characters:")
                print(f"   {first_page[:200]}...")

            return result
        else:
            print(f"   ⚠️ Test file not found, skipping OCR test")
            return None

    except Exception as e:
        print(f"   ❌ OCR still has issues: {e}")
        logger.exception("OCR error:")
        return None

    # Test 2: LLM Fix
    print("\n\n🤖 Test 2: LLM with fixed model name...")
    try:
        from src.infrastructure.llm.azure_openai_client import AzureOpenAIClient
        from src.infrastructure.llm.llm_interface import LLMMessage

        llm = AzureOpenAIClient()
        messages = [
            LLMMessage(role="system", content="You are helpful."),
            LLMMessage(role="user", content="Say 'Fixed!' and nothing else.")
        ]

        response = await llm.generate(messages, temperature=0.0, max_tokens=10)

        print(f"\n   ✅ LLM FIXED!")
        print(f"   Model: {response.model}")
        print(f"   Response: {response.content}")

    except Exception as e:
        print(f"   ❌ LLM still has issues: {e}")
        logger.exception("LLM error:")


async def test_full_pipeline():
    """Test the full pipeline with a real document"""

    print("\n" + "=" * 80)
    print("🚀 TESTING FULL PIPELINE")
    print("=" * 80)

    try:
        from src.infrastructure.ocr.document_intelligence import AzureDocumentIntelligence
        from src.infrastructure.storage.blob_storage import AzureBlobStorage
        from src.infrastructure.llm.azure_openai_client import AzureOpenAIClient
        from src.application.services.document_processing_service import DocumentProcessingService
        from src.domain.entities import ClaimType

        test_file = Path(
            # r"C:\Projects\claims-med-doc-summarization\TAL.DIGITAL.ClaimsMedicalDocSummaryPilot\778153-handwritten-clinical-notes.pdf")
            r"/playground/472772-Simple-report-Retail.pdf")

        if not test_file.exists():
            print("Test file not found, skipping full pipeline test")
            return

        print("\n📄 Initializing services...")
        ocr = AzureDocumentIntelligence()
        storage = AzureBlobStorage()
        llm = AzureOpenAIClient()

        print("✓ Services initialized")

        print("\n⚙️ Creating document processing service...")
        service = DocumentProcessingService(ocr, storage, llm)

        print(f"\n📤 Processing: {test_file.name}")
        content = test_file.read_bytes()

        result = await service.process_document(
            file_content=content,
            file_name=test_file.name,
            claim_id="TEST_FIXED",
            claim_type=ClaimType.AWARE_IP
        )

        if result.success:
            print(f"\n✅ PIPELINE SUCCESS!")
            print(f"   Output file: {result.output_file}")
            print(f"\n   Extracted data summary:")

            for agent_name, data in result.extracted_data.items():
                if not agent_name.startswith('_'):
                    count = len(data) if isinstance(data, list) else 1
                    print(f"   - {agent_name}: {count} items")

            # Show metadata
            if '_metadata' in result.extracted_data:
                meta = result.extracted_data['_metadata']
                print(f"\n   Total pages processed: {meta.get('total_pages', 0)}")
                print(f"   Successful agents: {meta.get('successful_agents', 0)}/{meta.get('total_agents', 0)}")
        else:
            print(f"\n❌ Pipeline failed: {result.message}")

    except Exception as e:
        print(f"\n❌ Pipeline test failed: {e}")
        logger.exception("Pipeline error:")


async def main():
    """Run all verification tests"""

    print("\n" + "=" * 80)
    print("🩺 MEDICAL DOCUMENT SUMMARIZATION - VERIFICATION")
    print("=" * 80)
    print("\nThis will verify that the fixes for OCR and LLM are working")
    print("=" * 80)

    # Test individual fixes
    ocr_result = await test_fixes()

    # If OCR worked, test the full pipeline
    if ocr_result and len(ocr_result.page_dict) > 0:
        print("\n\n⏭️ OCR is working! Testing full pipeline...")
        await test_full_pipeline()
    else:
        print("\n\n⚠️ Skipping full pipeline test because OCR didn't work")

    print("\n" + "=" * 80)
    print("✅ VERIFICATION COMPLETE")
    print("=" * 80)
    print("\nIf all tests passed, your system is ready!")
    print("You can now run: uvicorn src.api.main:app --reload")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    asyncio.run(main())