"""
Supervisor Agent - Orchestrates extraction agents
Implements the coordination logic from the architecture diagrams
"""
import logging
from typing import List, Dict, Any
from dataclasses import dataclass, field

from .base_agent import BaseAgent, AgentResult
from ..domain.entities import MedicalSummary

logger = logging.getLogger(__name__)


@dataclass
class SupervisorConfig:
    """Configuration for supervisor behavior"""
    pages_per_chunk: int = 50
    enable_parallel_execution: bool = True
    min_confidence_threshold: float = 0.5


class SupervisorAgent:
    """
    Supervisor that coordinates multiple extraction agents

    Responsibilities:
    1. Split documents into manageable chunks
    2. Coordinate agent execution
    3. Aggregate results from multiple agents
    4. Handle errors and retries
    """

    def __init__(
            self,
            agents: List[BaseAgent],
            config: SupervisorConfig = None
    ):
        self.agents = agents
        self.config = config or SupervisorConfig()
        self.logger = logging.getLogger(__name__)

    async def process_document(
            self,
            page_dict: Dict[int, str],
            word_confidence_dict: Dict[str, float],
            file_name: str
    ) -> Dict[str, List[AgentResult]]:
        """
        Process entire document through all agents

        Args:
            page_dict: Mapping of page numbers to content
            word_confidence_dict: OCR confidence scores
            file_name: Name of the file being processed

        Returns:
            Dictionary mapping agent names to their results
        """
        self.logger.info(
            f"Starting document processing with {len(self.agents)} agents"
        )

        # Split into chunks
        page_chunks = self._create_page_chunks(page_dict)

        # Process each chunk through all agents
        all_results = {agent.agent_name: [] for agent in self.agents}

        for chunk_idx, (chunk_pages, chunk_text) in enumerate(page_chunks):
            self.logger.info(
                f"Processing chunk {chunk_idx + 1}/{len(page_chunks)} "
                f"(pages {chunk_pages})"
            )

            chunk_results = await self._process_chunk(
                chunk_text=chunk_text,
                chunk_page_dict={p: page_dict[p] for p in chunk_pages},
                word_confidence_dict=word_confidence_dict
            )

            # Aggregate results by agent
            for agent_name, result in chunk_results.items():
                all_results[agent_name].append(result)

        self.logger.info("Document processing completed")
        return all_results

    async def _process_chunk(
            self,
            chunk_text: str,
            chunk_page_dict: Dict[int, str],
            word_confidence_dict: Dict[str, float]
    ) -> Dict[str, AgentResult]:
        """Process a single chunk through all agents"""
        results = {}

        for agent in self.agents:
            try:
                result = await agent.extract(
                    document_text=chunk_text,
                    page_dict=chunk_page_dict,
                    word_confidence_dict=word_confidence_dict
                )
                results[agent.agent_name] = result

                if not result.success:
                    self.logger.warning(
                        f"Agent {agent.agent_name} failed: {result.error_message}"
                    )
                elif result.confidence < self.config.min_confidence_threshold:
                    self.logger.warning(
                        f"Agent {agent.agent_name} low confidence: "
                        f"{result.confidence:.2f}"
                    )

            except Exception as e:
                self.logger.error(f"Agent {agent.agent_name} error: {e}")
                results[agent.agent_name] = AgentResult(
                    success=False,
                    data=None,
                    confidence=0.0,
                    page_references=[],
                    error_message=str(e)
                )

        return results

    def _create_page_chunks(
            self,
            page_dict: Dict[int, str]
    ) -> List[tuple[List[int], str]]:
        """
        Split pages into chunks for processing

        Returns:
            List of tuples (page_numbers, combined_text)
        """
        sorted_pages = sorted(page_dict.keys())
        chunks = []

        for i in range(0, len(sorted_pages), self.config.pages_per_chunk):
            chunk_pages = sorted_pages[i:i + self.config.pages_per_chunk]
            chunk_text = "\n\n".join([
                f"=== PAGE {p} ===\n{page_dict[p]}"
                for p in chunk_pages
            ])
            chunks.append((chunk_pages, chunk_text))

        return chunks