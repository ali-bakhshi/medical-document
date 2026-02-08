"""
Azure Document Intelligence implementation of OCR interface
FIXED: Using correct Azure Document Intelligence API v4.0+ syntax
"""
import logging
from typing import Dict, List, Any
from azure.identity import DefaultAzureCredential
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest, AnalyzeResult

from .ocr_interface import IOCRService, OCRResult
from ...domain.exceptions import InvalidDocumentException
from config.settings import get_settings

logger = logging.getLogger(__name__)


class AzureDocumentIntelligence(IOCRService):
    """Azure Document Intelligence OCR implementation"""

    def __init__(self):
        settings = get_settings()
        self.credential = DefaultAzureCredential()
        self.client = DocumentIntelligenceClient(
            endpoint=settings.document_intelligence_endpoint,
            credential=self.credential
        )
        logger.info("Azure Document Intelligence client initialized")

    async def analyze_document(
            self,
            file_content: bytes,
            file_extension: str,
            pages_per_request: int = 30
    ) -> OCRResult:
        """Analyze document using Azure Document Intelligence"""
        try:
            if file_extension.lower() == '.pdf':
                return await self._analyze_pdf(file_content, pages_per_request)
            else:
                return await self._analyze_other(file_content)
        except Exception as e:
            logger.error(f"Document analysis failed: {e}")
            raise InvalidDocumentException(f"Failed to analyze document: {e}")

    async def _analyze_pdf(
            self,
            file_content: bytes,
            pages_per_request: int
    ) -> OCRResult:
        """Analyze PDF with pagination"""
        start_page = 1
        end_page = pages_per_request
        all_results = []

        while True:
            try:
                logger.info(f"Processing pages {start_page}-{end_page}...")

                # ✅ CORRECT API CALL for Azure Document Intelligence SDK v1.0.0+
                # The SDK expects: begin_analyze_document(model_id, body, **kwargs)
                # where body should be the bytes directly, not wrapped

                poller = self.client.begin_analyze_document(
                    model_id="prebuilt-layout",
                    body=file_content,  # ✅ FIXED: Pass bytes as 'body' parameter
                    content_type="application/pdf",
                    pages=f"{start_page}-{end_page}"
                )

                result = poller.result()
                all_results.append(result)

                logger.info(f"✓ Successfully processed pages {start_page}-{end_page}")

                # Check if we got fewer pages than requested (means we're at the end)
                if hasattr(result, 'pages') and len(result.pages) < pages_per_request:
                    logger.info(f"Reached end of document at page {start_page + len(result.pages) - 1}")
                    break

                start_page = end_page + 1
                end_page += pages_per_request

            except Exception as e:
                error_str = str(e).lower()
                # Check if we've reached the end of the document
                if any(phrase in error_str for phrase in ["invalid", "404", "invalid page", "out of range"]):
                    logger.info(f"No more pages after page {start_page - 1}")
                    break
                else:
                    logger.error(f"Error processing pages {start_page}-{end_page}: {e}")
                    # For the first batch, re-raise the error
                    if start_page == 1 and not all_results:
                        raise
                    # For subsequent batches, just stop processing
                    break

        if not all_results:
            raise InvalidDocumentException("No pages were successfully processed")

        return self._process_results(all_results)

    async def _analyze_other(self, file_content: bytes) -> OCRResult:
        """Analyze non-PDF documents"""
        try:
            logger.info("Processing non-PDF document...")

            # ✅ CORRECT API CALL
            poller = self.client.begin_analyze_document(
                model_id="prebuilt-layout",
                body=file_content,  # ✅ FIXED: Pass bytes as 'body' parameter
                content_type="application/octet-stream"
            )

            result = poller.result()
            logger.info("✓ Document processed successfully")

            return self._process_results([result])

        except Exception as e:
            logger.error(f"Document analysis failed: {e}")
            raise InvalidDocumentException(f"Failed to analyze document: {e}")

    def _process_results(self, results: List[AnalyzeResult]) -> OCRResult:
        """Process and aggregate Document Intelligence results"""
        all_paragraphs = []
        all_tables = []
        page_dict = {}
        word_confidence_dict = {}
        total_confidence = 0.0
        word_count = 0

        logger.info(f"Processing {len(results)} result batches...")

        for result in results:
            # Extract paragraphs
            if hasattr(result, 'paragraphs') and result.paragraphs:
                for para in result.paragraphs:
                    all_paragraphs.append({
                        'role': para.role if hasattr(para, 'role') else '',
                        'content': para.content
                    })

            # Extract tables
            if hasattr(result, 'tables') and result.tables:
                for table in result.tables:
                    all_tables.append(self._process_table(table))

            # Extract page content and word confidences
            if hasattr(result, 'pages') and result.pages:
                for page in result.pages:
                    page_content = []

                    if hasattr(page, 'words') and page.words:
                        for word in page.words:
                            page_content.append(word.content)
                            word_confidence_dict[word.content] = round(word.confidence, 2)
                            total_confidence += word.confidence
                            word_count += 1

                    page_dict[page.page_number] = " ".join(page_content)
                    logger.debug(f"Processed page {page.page_number}: {len(page_content)} words")

        avg_confidence = total_confidence / word_count if word_count > 0 else 0.0

        logger.info(f"✓ Extraction complete: {len(page_dict)} pages, {word_count} words, {avg_confidence:.2%} confidence")

        return OCRResult(
            paragraphs=all_paragraphs,
            tables=all_tables,
            page_dict=page_dict,
            word_confidence_dict=word_confidence_dict,
            average_confidence=round(avg_confidence, 2)
        )

    def _process_table(self, table: Any) -> Dict[str, str]:
        """Convert table to TSV and HTML formats"""
        # ✅ FIXED: Handle None values for row_count and column_count
        rows = table.row_count if table.row_count is not None else 0
        cols = table.column_count if table.column_count is not None else 0

        if rows == 0 or cols == 0:
            logger.warning(f"Table has invalid dimensions: {rows}x{cols}, skipping")
            return {'tsv': '', 'html': '<table></table>'}

        matrix = [["" for _ in range(cols)] for _ in range(rows)]

        if hasattr(table, 'cells') and table.cells:
            for cell in table.cells:
                # ✅ FIXED: Handle None values for spans and indices
                row_span = getattr(cell, 'row_span', 1) or 1
                col_span = getattr(cell, 'column_span', 1) or 1
                row_idx = getattr(cell, 'row_index', 0) or 0
                col_idx = getattr(cell, 'column_index', 0) or 0
                content = getattr(cell, 'content', '') or ''

                for r in range(row_span):
                    for c in range(col_span):
                        current_row = row_idx + r
                        current_col = col_idx + c
                        if current_row < rows and current_col < cols:
                            matrix[current_row][current_col] = content

        tsv = "\n".join(["\t".join(row) for row in matrix])
        html = "<table>\n" + "\n".join([
            "<tr>" + "".join([f"<td>{cell}</td>" for cell in row]) + "</tr>"
            for row in matrix
        ]) + "\n</table>"

        return {'tsv': tsv, 'html': html}