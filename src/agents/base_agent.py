"""
Base Agent class that all specific agents inherit from
"""
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Generic, TypeVar
from pydantic import BaseModel

from ..infrastructure.llm.llm_interface import ILLMService, LLMMessage
from ..domain.value_objects import PageReference

logger = logging.getLogger(__name__)

T = TypeVar('T', bound=BaseModel)


class AgentResult(BaseModel):
    """Standard agent result"""
    success: bool
    data: Any
    confidence: float
    page_references: List[PageReference]
    error_message: Optional[str] = None


class BaseAgent(ABC, Generic[T]):
    """
    Base class for all extraction agents

    Each agent is responsible for extracting specific information
    following the Single Responsibility Principle
    """

    def __init__(
            self,
            llm_service: ILLMService,
            agent_name: str,
            prompt_template: str
    ):
        self.llm_service = llm_service
        self.agent_name = agent_name
        self.prompt_template = prompt_template
        self.logger = logging.getLogger(f"{__name__}.{agent_name}")

    @abstractmethod
    def get_response_model(self) -> type[T]:
        """Return the Pydantic model for structured output"""
        pass

    @abstractmethod
    def build_prompt(
            self,
            document_text: str,
            page_dict: Dict[int, str],
            **kwargs
    ) -> str:
        """Build the specific prompt for this agent"""
        pass

    async def extract(
            self,
            document_text: str,
            page_dict: Dict[int, str],
            word_confidence_dict: Dict[str, float],
            file_name: str,
            **kwargs
    ) -> AgentResult:
        """
        Main extraction method

        Args:
            document_text: Full document text
            page_dict: Dictionary mapping page numbers to text
            word_confidence_dict: OCR confidence scores
            **kwargs: Additional parameters for specific agents

        Returns:
            AgentResult with extracted data
        """
        try:
            self.logger.info(f"Starting extraction with {self.agent_name} for {file_name}")

            # Store file_name in kwargs for Pydantic validator
            kwargs['_file_name'] = file_name

            # Build prompt with file_name
            prompt = self.build_prompt(
                document_text,
                page_dict,
                file_name=file_name,
                **kwargs
            )

            # Prepare messages
            messages = [
                LLMMessage(role="system", content=self.prompt_template),
                LLMMessage(role="user", content=prompt)
            ]

            # Get structured response
            response_model = self.get_response_model()

            # ← ADD THIS: Inject file_name into model context
            extracted_data = await self.llm_service.generate_structured(
                messages=messages,
                response_model=response_model
            )

            # Post-process to ensure file_name is set
            extracted_data = self._ensure_file_name(extracted_data, file_name)

            # Calculate confidence
            confidence = self._calculate_confidence(
                extracted_data,
                word_confidence_dict
            )

            # Extract page references
            page_refs = self._extract_page_references(extracted_data)

            self.logger.info(
                f"{self.agent_name} extraction completed with "
                f"confidence {confidence:.2f}"
            )

            return AgentResult(
                success=True,
                data=extracted_data,
                confidence=confidence,
                page_references=page_refs
            )

        except Exception as e:
            self.logger.error(f"{self.agent_name} extraction failed: {e}")
            return AgentResult(
                success=False,
                data=None,
                confidence=0.0,
                page_references=[],
                error_message=str(e)
            )

    def _ensure_file_name(self, data: BaseModel, file_name: str) -> BaseModel:
        """
        Post-process extracted data to ensure all page_references have correct file_name

        This fixes the "None" file_name issue when LLM doesn't include it
        """
        if not hasattr(data, 'page_references'):
            return data

        # Get page_references
        page_refs = getattr(data, 'page_references', [])

        if not page_refs:
            return data

        # Fix any page_references with missing or "None" file_name
        fixed_refs = []
        for ref in page_refs:
            ref_dict = ref.dict() if hasattr(ref, 'dict') else ref

            # If file_name is None, "None", empty, or "unknown.pdf", fix it
            current_file = ref_dict.get('file_name', '')
            if not current_file or current_file in ['None', 'null', 'unknown.pdf']:
                ref_dict['file_name'] = file_name

            fixed_refs.append(ref_dict)

        # Update the data
        if fixed_refs:
            # Create new instance with fixed refs
            data_dict = data.dict()
            data_dict['page_references'] = fixed_refs
            return type(data)(**data_dict)

        return data

    def _calculate_confidence(
            self,
            extracted_data: BaseModel,
            word_confidence_dict: Dict[str, float]
    ) -> float:
        """
        Calculate confidence score based on OCR confidence of extracted text

        This implements the requirement from 1.03 for confidence scoring
        """
        if not word_confidence_dict:
            return 0.5  # Default if no OCR confidence available

        # Extract all text values from the extracted data
        text_values = self._extract_text_values(extracted_data)

        if not text_values:
            return 0.5

        # Calculate average confidence for words that appear in extraction
        confidences = []
        for text in text_values:
            words = text.split()
            for word in words:
                if word in word_confidence_dict:
                    confidences.append(word_confidence_dict[word])

        if confidences:
            return round(sum(confidences) / len(confidences), 2)
        return 0.5

    def _extract_text_values(self, data: BaseModel) -> List[str]:
        """Extract all string values from Pydantic model"""
        texts = []
        for field_name, field_value in data.__dict__.items():
            if isinstance(field_value, str):
                texts.append(field_value)
            elif isinstance(field_value, list):
                for item in field_value:
                    if isinstance(item, str):
                        texts.append(item)
                    elif isinstance(item, BaseModel):
                        texts.extend(self._extract_text_values(item))
        return texts

    def _extract_page_references(self, data: BaseModel) -> List[PageReference]:
        """Extract page references from the extracted data"""
        page_refs = []
        if hasattr(data, 'page_number'):
            if isinstance(data.page_number, int):
                page_refs.append(PageReference(
                    file_name="",  # Will be filled by service layer
                    page_number=data.page_number
                ))
            elif isinstance(data.page_number, list):
                for page_num in data.page_number:
                    page_refs.append(PageReference(
                        file_name="",
                        page_number=page_num
                    ))
        return page_refs