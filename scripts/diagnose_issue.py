"""
Diagnostic script to identify why extraction is failing
Run this first to see where the problem is
"""
import asyncio
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.logging_config import setup_logging
from config.settings import get_settings
import logging

# Setup detailed logging
setup_logging(log_level="DEBUG")
logger = logging.getLogger(__name__)


async def diagnose_ocr():
    """Test OCR service"""
    print("\n" + "=" * 80)
    print("🔍 STEP 1: Testing OCR (Document Intelligence)")
    print("=" * 80)

    try:
        from src.infrastructure.ocr.document_intelligence import AzureDocumentIntelligence

        # Test file path
        test_file = Path(
            r"/playground/778153-handwritten-clinical-notes.pdf")

        if not test_file.exists():
            print(f"❌ Test file not found: {test_file}")
            print(f"   Please update the path in this script")
            return False

        print(f"✓ Test file found: {test_file.name} ({test_file.stat().st_size / 1024:.1f} KB)")

        # Initialize OCR
        print("\n📝 Initializing Document Intelligence...")
        ocr_service = AzureDocumentIntelligence()
        print("✓ OCR service initialized")

        # Read file
        print("\n📄 Reading file...")
        file_content = test_file.read_bytes()
        print(f"✓ File loaded: {len(file_content)} bytes")

        # Analyze document
        print("\n🔬 Analyzing document (this may take 30-60 seconds)...")
        result = await ocr_service.analyze_document(
            file_content=file_content,
            file_extension=".pdf",
            pages_per_request=30
        )

        print(f"\n✅ OCR SUCCESSFUL!")
        print(f"   Pages extracted: {len(result.page_dict)}")
        print(f"   Average confidence: {result.average_confidence:.2%}")
        print(f"   Total words: {len(result.word_confidence_dict)}")

        # Show sample of first page
        if result.page_dict:
            first_page = list(result.page_dict.values())[0]
            print(f"\n📋 First page sample (first 500 chars):")
            print("-" * 80)
            print(first_page[:500])
            print("-" * 80)

        return True

    except Exception as e:
        print(f"\n❌ OCR FAILED: {e}")
        logger.exception("OCR error details:")
        return False


async def diagnose_llm():
    """Test LLM service"""
    print("\n" + "=" * 80)
    print("🔍 STEP 2: Testing LLM (Azure OpenAI)")
    print("=" * 80)

    try:
        from src.infrastructure.llm.azure_openai_client import AzureOpenAIClient
        from src.infrastructure.llm.llm_interface import LLMMessage

        print("\n🤖 Initializing Azure OpenAI...")
        llm_service = AzureOpenAIClient()
        print("✓ LLM service initialized")

        print("\n💬 Testing simple generation...")
        messages = [
            LLMMessage(role="system", content="You are a helpful assistant."),
            LLMMessage(role="user", content="Say 'Hello, I am working!' and nothing else.")
        ]

        response = await llm_service.generate(messages, temperature=0.0, max_tokens=50)

        print(f"\n✅ LLM SUCCESSFUL!")
        print(f"   Model: {response.model}")
        print(f"   Response: {response.content}")
        print(f"   Tokens used: {response.usage.get('total_tokens', 'N/A')}")

        return True

    except Exception as e:
        print(f"\n❌ LLM FAILED: {e}")
        logger.exception("LLM error details:")
        return False


async def diagnose_storage():
    """Test Storage service"""
    print("\n" + "=" * 80)
    print("🔍 STEP 3: Testing Storage (Azure Blob)")
    print("=" * 80)

    try:
        from src.infrastructure.storage.blob_storage import AzureBlobStorage

        print("\n☁️ Initializing Blob Storage...")
        storage_service = AzureBlobStorage()
        print("✓ Storage service initialized")

        settings = get_settings()

        print(f"\n📦 Testing container access: {settings.ingestion_container}")
        files = await storage_service.list_files(
            container_name=settings.ingestion_container
        )

        print(f"\n✅ STORAGE SUCCESSFUL!")
        print(f"   Container accessible: {settings.ingestion_container}")
        print(f"   Files found: {len(files)}")
        if files:
            print(f"   Sample files: {files[:3]}")

        return True

    except Exception as e:
        print(f"\n❌ STORAGE FAILED: {e}")
        logger.exception("Storage error details:")
        return False


async def diagnose_agent():
    """Test a single agent with sample data"""
    print("\n" + "=" * 80)
    print("🔍 STEP 4: Testing Agent Extraction")
    print("=" * 80)

    try:
        from src.infrastructure.llm.azure_openai_client import AzureOpenAIClient
        from src.agents.extraction_agents.claimant_demographics_agent import ClaimantDemographicsAgent

        print("\n👤 Testing ClaimantDemographicsAgent...")

        llm_service = AzureOpenAIClient()
        agent = ClaimantDemographicsAgent(llm_service)

        # Sample medical text
        sample_text = """
        Patient Name: John Smith
        Date of Birth: 15/03/1980
        Height: 175 cm
        Weight: 80 kg

        Chief Complaint: Lower back pain since motor vehicle accident on 10/01/2024
        """

        page_dict = {1: sample_text}
        word_confidence = {"Patient": 0.95, "John": 0.98, "Smith": 0.97}

        print("\n🔬 Running extraction...")
        result = await agent.extract(
            document_text=sample_text,
            page_dict=page_dict,
            word_confidence_dict=word_confidence
        )

        if result.success:
            print(f"\n✅ AGENT SUCCESSFUL!")
            print(f"   Confidence: {result.confidence:.2%}")
            print(f"   Extracted data:")
            print(f"   - Name: {result.data.name}")
            print(f"   - DOB: {result.data.date_of_birth}")
            print(f"   - Height: {result.data.height_cm}")
            print(f"   - Weight: {result.data.weight_kg}")
            return True
        else:
            print(f"\n❌ AGENT FAILED: {result.error_message}")
            return False

    except Exception as e:
        print(f"\n❌ AGENT TEST FAILED: {e}")
        logger.exception("Agent error details:")
        return False


async def diagnose_settings():
    """Check configuration"""
    print("\n" + "=" * 80)
    print("🔍 STEP 0: Checking Configuration")
    print("=" * 80)

    try:
        settings = get_settings()

        print("\n⚙️ Configuration Status:")
        print(f"   Document Intelligence: {settings.document_intelligence_endpoint[:50]}...")
        print(f"   Azure OpenAI: {settings.azure_openai_endpoint[:50]}...")
        print(f"   OpenAI Deployment: {settings.azure_openai_deployment}")
        print(f"   Blob Storage: {settings.blob_storage_endpoint[:50]}...")
        print(f"   Ingestion Container: {settings.ingestion_container}")
        print(f"   Output Container: {settings.output_container}")
        print(f"   Pages per chunk: {settings.pages_per_chunk}")
        print(f"   Max tokens: {settings.llm_max_tokens}")

        print("\n✓ Configuration loaded successfully")
        return True

    except Exception as e:
        print(f"\n❌ Configuration error: {e}")
        return False


async def main():
    """Run all diagnostics"""
    print("\n" + "=" * 80)
    print("🏥 MEDICAL DOCUMENT SUMMARIZATION - DIAGNOSTIC TOOL")
    print("=" * 80)

    results = []

    # Step 0: Check config
    results.append(("Configuration", await diagnose_settings()))

    # Step 1: Test OCR
    results.append(("OCR (Document Intelligence)", await diagnose_ocr()))

    # Step 2: Test LLM
    results.append(("LLM (Azure OpenAI)", await diagnose_llm()))

    # Step 3: Test Storage
    results.append(("Storage (Blob)", await diagnose_storage()))

    # Step 4: Test Agent
    results.append(("Agent Extraction", await diagnose_agent()))

    # Summary
    print("\n" + "=" * 80)
    print("📊 DIAGNOSTIC SUMMARY")
    print("=" * 80)

    for name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} - {name}")

    all_passed = all(result[1] for result in results)

    if all_passed:
        print("\n🎉 All diagnostics passed! Your system should work.")
    else:
        print("\n⚠️ Some diagnostics failed. Please fix the issues above.")
        print("\nCommon fixes:")
        print("1. OCR fails: Check Document Intelligence endpoint and permissions")
        print("2. LLM fails: Check Azure OpenAI deployment name and endpoint")
        print("3. Storage fails: Check blob storage endpoint and container names")
        print("4. Agent fails: Usually means OCR or LLM issue")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    asyncio.run(main())