"""
Debug script to test blob storage upload
Run this to diagnose the upload issue
"""
import asyncio
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.infrastructure.storage.blob_storage import AzureBlobStorage
from config.settings import get_settings
from config.logging_config import setup_logging


async def test_upload():
    """Test blob storage upload"""
    setup_logging(log_level="DEBUG")

    print("\n" + "=" * 80)
    print("TESTING BLOB STORAGE UPLOAD")
    print("=" * 80 + "\n")

    # Initialize storage
    settings = get_settings()
    storage = AzureBlobStorage()

    print(f"Storage Account: {settings.storage_account_name}")
    print(f"Ingestion Container: {settings.ingestion_container}")

    # Test data
    test_file_name = "TEST_001/test_upload.txt"
    test_data = b"This is a test file for debugging upload issues."

    print(f"\nAttempting to upload: {test_file_name}")
    print(f"Data size: {len(test_data)} bytes")

    try:
        # Test upload
        success = await storage.upload_file(
            container_name=settings.ingestion_container,
            file_name=test_file_name,
            data=test_data
        )

        if success:
            print("✅ UPLOAD SUCCESSFUL!")

            # Test exists
            print(f"\nChecking if file exists...")
            exists = await storage.file_exists(
                container_name=settings.ingestion_container,
                file_name=test_file_name
            )
            print(f"File exists: {exists}")

            # Test download
            if exists:
                print(f"\nDownloading file...")
                downloaded = await storage.download_file(
                    container_name=settings.ingestion_container,
                    file_name=test_file_name
                )
                print(f"Downloaded {len(downloaded)} bytes")
                print(f"Content matches: {downloaded == test_data}")
        else:
            print("❌ UPLOAD FAILED - returned False")

    except Exception as e:
        print(f"❌ UPLOAD FAILED - Exception raised:")
        print(f"   Type: {type(e).__name__}")
        print(f"   Message: {str(e)}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 80 + "\n")


async def test_real_pdf():
    """Test with actual PDF file"""
    setup_logging(log_level="DEBUG")

    print("\n" + "=" * 80)
    print("TESTING WITH REAL PDF FILE")
    print("=" * 80 + "\n")

    # Path to your PDF
    pdf_path = Path(
        r"C:\Projects\claims-med-doc-summarization\TAL.DIGITAL.ClaimsMedicalDocSummaryPilot\472772-Simple-report-Retail.pdf")

    if not pdf_path.exists():
        print(f"❌ PDF not found: {pdf_path}")
        return

    print(f"Reading PDF: {pdf_path.name}")
    pdf_content = pdf_path.read_bytes()
    print(f"PDF size: {len(pdf_content) / 1024 / 1024:.2f} MB")

    # Initialize storage
    settings = get_settings()
    storage = AzureBlobStorage()

    blob_name = f"CLAIM_001/{pdf_path.name}"
    print(f"\nUploading to: {blob_name}")

    try:
        success = await storage.upload_file(
            container_name=settings.ingestion_container,
            file_name=blob_name,
            data=pdf_content
        )

        if success:
            print("✅ PDF UPLOAD SUCCESSFUL!")
        else:
            print("❌ PDF UPLOAD FAILED - returned False")

    except Exception as e:
        print(f"❌ PDF UPLOAD FAILED:")
        print(f"   {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 80 + "\n")


async def check_containers():
    """Check if containers exist"""
    setup_logging(log_level="DEBUG")

    print("\n" + "=" * 80)
    print("CHECKING CONTAINERS")
    print("=" * 80 + "\n")

    settings = get_settings()
    storage = AzureBlobStorage()

    containers = [
        settings.ingestion_container,
        settings.extraction_container,
        settings.output_container
    ]

    for container in containers:
        print(f"Checking container: {container}")
        try:
            # Try listing files
            files = await storage.list_files(
                container_name=container,
                prefix=""
            )
            print(f"  ✅ Exists - contains {len(files)} files")
            if files:
                print(f"     Sample files: {files[:3]}")
        except Exception as e:
            print(f"  ❌ Error: {type(e).__name__}: {str(e)}")

    print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Debug blob storage uploads")
    parser.add_argument(
        'test',
        choices=['upload', 'pdf', 'containers', 'all'],
        help='Which test to run'
    )

    args = parser.parse_args()

    if args.test == 'upload':
        asyncio.run(test_upload())
    elif args.test == 'pdf':
        asyncio.run(test_real_pdf())
    elif args.test == 'containers':
        asyncio.run(check_containers())
    elif args.test == 'all':
        asyncio.run(check_containers())
        asyncio.run(test_upload())
        asyncio.run(test_real_pdf())