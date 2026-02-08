"""
Unit tests for FunctionalLimitationsAgent
"""
import pytest
from unittest.mock import AsyncMock

from src.agents.extraction_agents.functional_limitations_agent import (
    FunctionalLimitationsAgent,
    FunctionalLimitationsExtraction,
    ActivityExtraction
)


class TestFunctionalLimitationsAgent:
    """Test FunctionalLimitationsAgent"""

    @pytest.fixture
    def agent(self, mock_llm_service):
        """Create agent instance"""
        return FunctionalLimitationsAgent(mock_llm_service)

    def test_agent_initialization(self, agent):
        """Test agent is properly initialized"""
        assert agent.agent_name == "FunctionalLimitationsAgent"
        assert agent.prompt_template is not None

    def test_build_prompt(self, agent, sample_page_dict):
        """Test prompt building"""
        prompt = agent.build_prompt(
            document_text="Test",
            page_dict=sample_page_dict
        )

        assert "PAGE 1" in prompt
        assert "PAGE 2" in prompt
        assert "PAGE 3" in prompt

    @pytest.mark.asyncio
    async def test_extract_activities(
            self,
            agent,
            sample_page_dict,
            sample_word_confidence,
            mock_llm_service
    ):
        """Test extracting activities"""
        # Setup mock response
        mock_extraction = FunctionalLimitationsExtraction(
            activities=[
                ActivityExtraction(
                    activity_name="Walking",
                    can_perform="partially",
                    comments="Can walk short distances",
                    page_number=[2],
                    self_reported_or_assessed="assessed",
                    date="15/03/2024"
                )
            ]
        )
        mock_llm_service.generate_structured.return_value = mock_extraction

        # Run extraction
        result = await agent.extract(
            document_text="Test document",
            page_dict=sample_page_dict,
            word_confidence_dict=sample_word_confidence
        )

        # Assertions
        assert result.success
        assert len(result.data.activities) == 1
        assert result.data.activities[0].activity_name == "Walking"