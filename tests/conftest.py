"""
Shared pytest fixtures
"""
import pytest
from unittest.mock import Mock, AsyncMock
from typing import Dict

from src.infrastructure.ocr.ocr_interface import OCRResult
from src.infrastructure.llm.llm_interface import ILLMService, LLMResponse
from src.domain.entities import Claimant, MedicalDocument


@pytest.fixture
def sample_page_dict() -> Dict[int, str]:
    """Sample page dictionary for testing"""
    return {
        1: "Patient John Smith, DOB 01/01/1980. Complains of back pain.",
        2: "Physical examination shows limited mobility. Can walk but with difficulty.",
        3: "Treated by Dr. Sarah Johnson, GP. Regular appointments since March 2024."
    }


@pytest.fixture
def sample_word_confidence() -> Dict[str, float]:
    """Sample word confidence scores"""
    return {
        "Patient": 0.95,
        "John": 0.98,
        "Smith": 0.96,
        "back": 0.92,
        "pain": 0.94,
        "Dr": 0.97,
        "Sarah": 0.93,
        "Johnson": 0.95
    }


@pytest.fixture
def mock_ocr_service():
    """Mock OCR service"""
    mock = Mock()
    mock.analyze_document = AsyncMock(return_value=OCRResult(
        paragraphs=[{"role": "", "content": "Test content"}],
        tables=[],
        page_dict={1: "Test page content"},
        word_confidence_dict={"test": 0.95},
        average_confidence=0.95
    ))
    return mock


@pytest.fixture
def mock_storage_service():
    """Mock storage service"""
    mock = Mock()
    mock.upload_file = AsyncMock(return_value=True)
    mock.download_file = AsyncMock(return_value=b'{"test": "data"}')
    mock.list_files = AsyncMock(return_value=["file1.json", "file2.json"])
    mock.file_exists = AsyncMock(return_value=True)
    return mock


@pytest.fixture
def mock_llm_service():
    """Mock LLM service"""
    mock = Mock(spec=ILLMService)
    mock.generate = AsyncMock(return_value=LLMResponse(
        content='{"activities": []}',
        model="gpt-4",
        usage={"total_tokens": 100}
    ))
    mock.generate_structured = AsyncMock()
    return mock
