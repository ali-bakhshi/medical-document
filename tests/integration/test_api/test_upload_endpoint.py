"""
Integration tests for upload endpoint
"""
import pytest
from httpx import AsyncClient
from io import BytesIO

from src.api.main import app


@pytest.mark.asyncio
async def test_upload_endpoint_success():
    """Test successful file upload"""
    async with AsyncClient(app=app, base_url="http://test") as client:
        # Create fake PDF file
        file_content = b"%PDF-1.4 fake pdf content"
        files = {
            "files": ("test.pdf", BytesIO(file_content), "application/pdf")
        }
        data = {
            "claim_id": "TEST_123",
            "claim_type": "aware_ip"
        }

        response = await client.post(
            "/api/v1/upload",
            files=files,
            data=data
        )

        assert response.status_code == 200
        result = response.json()
        assert "results" in result


@pytest.mark.asyncio
async def test_upload_endpoint_invalid_file_type():
    """Test upload with invalid file type"""
    async with AsyncClient(app=app, base_url="http://test") as client:
        files = {
            "files": ("test.txt", BytesIO(b"text content"), "text/plain")
        }
        data = {
            "claim_id": "TEST_123",
            "claim_type": "aware_ip"
        }

        response = await client.post(
            "/api/v1/upload",
            files=files,
            data=data
        )

        assert response.status_code == 200
        result = response.json()
        assert not result["success"]