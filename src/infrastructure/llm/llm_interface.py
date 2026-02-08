"""
LLM Service Interface
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from pydantic import BaseModel


class LLMMessage(BaseModel):
    """Standard message format"""
    role: str  # "system", "user", "assistant"
    content: str


class LLMResponse(BaseModel):
    """Standard LLM response"""
    content: str
    model: str
    usage: Optional[Dict[str, int]] = None


class ILLMService(ABC):
    """Interface for LLM services"""

    @abstractmethod
    async def generate(
            self,
            messages: List[LLMMessage],
            temperature: float = 0.0,
            max_tokens: int = 16000
    ) -> LLMResponse:
        """Generate response from LLM"""
        pass

    @abstractmethod
    async def generate_structured(
            self,
            messages: List[LLMMessage],
            response_model: type[BaseModel],
            temperature: float = 0.0
    ) -> BaseModel:
        """Generate structured response using Pydantic model"""
        pass