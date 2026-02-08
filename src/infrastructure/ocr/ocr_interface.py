"""
OCR Service Interface - defines contract for OCR implementations
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, List
from dataclasses import dataclass


@dataclass
class OCRResult:
    """Standardized OCR result"""
    paragraphs: List[Dict[str, str]]
    tables: List[Dict[str, str]]
    page_dict: Dict[int, str]
    word_confidence_dict: Dict[str, float]
    average_confidence: float


class IOCRService(ABC):
    """Interface for OCR services"""

    @abstractmethod
    async def analyze_document(
            self,
            file_content: bytes,
            file_extension: str,
            pages_per_request: int = 30
    ) -> OCRResult:
        """
        Analyze document and extract text

        Args:
            file_content: Raw file bytes
            file_extension: File extension (.pdf, .docx, etc.)
            pages_per_request: Number of pages to process per API call

        Returns:
            OCRResult with extracted content
        """
        pass
