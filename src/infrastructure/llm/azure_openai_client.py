"""
Azure OpenAI implementation of LLM interface
FIXED: Handle model name correctly and improve error handling
"""
import logging
import json
from typing import List
from pydantic import BaseModel
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.output_parsers import PydanticOutputParser

from .llm_interface import ILLMService, LLMMessage, LLMResponse
from config.settings import get_settings

logger = logging.getLogger(__name__)


class AzureOpenAIClient(ILLMService):
    """Azure OpenAI implementation using LangChain"""

    def __init__(self):
        settings = get_settings()
        self.credential = DefaultAzureCredential()
        self.token_provider = get_bearer_token_provider(
            self.credential,
            "https://cognitiveservices.azure.com/.default"
        )

        self.deployment_name = settings.azure_openai_deployment

        self.llm = AzureChatOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_version=settings.azure_openai_api_version,
            azure_deployment=settings.azure_openai_deployment,
            azure_ad_token_provider=self.token_provider,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            verbose=False
        )

    async def generate(
            self,
            messages: List[LLMMessage],
            temperature: float = 0.0,
            max_tokens: int = 16000
    ) -> LLMResponse:
        """Generate response from Azure OpenAI"""
        try:
            # Convert to LangChain message format
            lc_messages = self._convert_messages(messages)

            # Generate response
            response = await self.llm.ainvoke(
                lc_messages,
                config={
                    "temperature": temperature,
                    "max_tokens": max_tokens
                }
            )

            # ✅ FIXED: Extract model name properly, with fallback
            model_name = (
                getattr(response, 'response_metadata', {}).get('model_name') or
                getattr(self.llm, 'model_name', None) or
                self.deployment_name or
                'unknown'
            )

            # Extract token usage
            usage = {}
            if hasattr(response, 'response_metadata'):
                token_usage = response.response_metadata.get('token_usage', {})
                if token_usage:
                    usage = {
                        'total_tokens': token_usage.get('total_tokens', 0),
                        'prompt_tokens': token_usage.get('prompt_tokens', 0),
                        'completion_tokens': token_usage.get('completion_tokens', 0)
                    }

            return LLMResponse(
                content=response.content,
                model=model_name,
                usage=usage
            )

        except Exception as e:
            logger.error(f"Azure OpenAI generation failed: {e}")
            raise

    async def generate_structured(
            self,
            messages: List[LLMMessage],
            response_model: type[BaseModel],
            temperature: float = 0.0
    ) -> BaseModel:
        """Generate structured response using Pydantic model"""
        try:
            # Create parser
            parser = PydanticOutputParser(pydantic_object=response_model)

            # Add format instructions to system message
            format_instructions = parser.get_format_instructions()

            # Enhance system message with format instructions
            enhanced_messages = self._add_format_instructions(
                messages,
                format_instructions
            )

            # Convert to LangChain format
            lc_messages = self._convert_messages(enhanced_messages)

            # Generate response
            response = await self.llm.ainvoke(
                lc_messages,
                config={"temperature": temperature}
            )

            # Parse response
            try:
                parsed = parser.parse(response.content)
                logger.debug(f"Successfully parsed structured response")
                return parsed

            except Exception as parse_error:
                # Try to extract JSON from response if direct parsing fails
                logger.warning(f"Direct parsing failed, attempting JSON extraction: {parse_error}")
                json_content = self._extract_json(response.content)

                if json_content:
                    logger.debug("Successfully extracted JSON from response")
                    return response_model.parse_obj(json_content)

                # Log the actual response for debugging
                logger.error(f"Failed to parse response. Content: {response.content[:500]}")
                raise

        except Exception as e:
            logger.error(f"Structured generation failed: {e}")
            raise

    def _convert_messages(self, messages: List[LLMMessage]) -> List:
        """Convert LLMMessage to LangChain message format"""
        lc_messages = []
        for msg in messages:
            if msg.role == "system":
                lc_messages.append(SystemMessage(content=msg.content))
            elif msg.role == "user":
                lc_messages.append(HumanMessage(content=msg.content))
            elif msg.role == "assistant":
                lc_messages.append(AIMessage(content=msg.content))
        return lc_messages

    def _add_format_instructions(
            self,
            messages: List[LLMMessage],
            format_instructions: str
    ) -> List[LLMMessage]:
        """Add format instructions to system message"""
        enhanced = messages.copy()

        # Find system message and enhance it
        for i, msg in enumerate(enhanced):
            if msg.role == "system":
                enhanced[i] = LLMMessage(
                    role="system",
                    content=f"{msg.content}\n\n{format_instructions}"
                )
                break

        return enhanced

    def _extract_json(self, content: str) -> dict:
        """Extract JSON from content that might have markdown code blocks"""
        import re

        # Try to find JSON in markdown code blocks
        json_match = re.search(r'```(?:json)?\s*(\{.*\})\s*```', content, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # Try to find raw JSON
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass

        return None