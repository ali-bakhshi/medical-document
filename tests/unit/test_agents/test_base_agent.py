"""
Unit tests for base agent
"""
import pytest
from unittest.mock import Mock, AsyncMock
from pydantic import BaseModel

from src.agents.base_agent import BaseAgent, AgentResult
from src.infrastructure.llm.llm_interface import ILLMService


class TestExtraction(BaseModel):
    """Test extraction model"""
    test_field: str
    page_number: int


class TestAgent(BaseAgent[TestExtraction]):
    """Test agent implementation"""

    def get_response_model(self):
        return TestExtraction

    def build_prompt(self, document_text, page_dict, **kwargs):
        return f"Extract from: {document_text}"


class TestBaseAgent:
    """Test BaseAgent functionality"""

    @pytest.fixture
    def agent(self, mock_llm_service):
        """Create test agent"""
        return TestAgent(
            llm_service=mock_llm_service,
            agent_name="TestAgent",
            prompt_template="Test prompt"
        )

    @pytest.mark.asyncio
    async def test_successful_extraction(
            self,
            agent,
            sample_page_dict,
            sample_word_confidence,
            mock_llm_service
    ):
        """Test successful extraction"""
        # Setup mock
        mock_llm_service.generate_structured.return_value = TestExtraction(
            test_field="extracted",
            page_number=1
        )

        # Run extraction
        result = await agent.extract(
            document_text="Test document",
            page_dict=sample_page_dict,
            word_confidence_dict=sample_word_confidence
        )

        # Assertions
        assert result.success
        assert result.data.test_field == "extracted"
        assert result.confidence > 0
        mock_llm_service.generate_structured.assert_called_once()

    @pytest.mark.asyncio
    async def test_extraction_with_error(
            self,
            agent,
            sample_page_dict,
            sample_word_confidence,
            mock_llm_service
    ):
        """Test extraction with error"""
        # Setup mock to raise exception
        mock_llm_service.generate_structured.side_effect = Exception("Test error")

        # Run extraction
        result = await agent.extract(
            document_text="Test document",
            page_dict=sample_page_dict,
            word_confidence_dict=sample_word_confidence
        )

        # Assertions
        assert not result.success
        assert result.error_message == "Test error"
        assert result.confidence == 0.0

    def test_calculate_confidence(self, agent, sample_word_confidence):
        """Test confidence calculation"""
        extraction = TestExtraction(
            test_field="Patient John Smith back pain",
            page_number=1
        )

        confidence = agent._calculate_confidence(
            extraction,
            sample_word_confidence
        )

        # Should calculate average of word confidences
        assert 0 < confidence <= 1
        assert isinstance(confidence, float)