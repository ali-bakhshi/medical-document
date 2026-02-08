"""
Value objects - immutable objects defined by their attributes
UPDATED: Enhanced PageReference to support grouped page numbers by file
"""
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional, List, Union, Dict, Any


@dataclass(frozen=True)
class DocumentType:
    """Immutable document type"""
    name: str
    requires_summary: bool

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class PageReference:
    """
    Reference to pages in a document - supports both single and multiple pages

    Examples:
        Single page: PageReference("doc.pdf", 5)
        Multiple pages: PageReference("doc.pdf", [1, 3, 5])
    """
    file_name: str
    page_number: Union[int, List[int]]  # Can be single page or list of pages

    def __str__(self) -> str:
        if isinstance(self.page_number, list):
            pages = ",".join(map(str, sorted(self.page_number)))
            return f"{self.file_name}:p{pages}"
        return f"{self.file_name}:p{self.page_number}"

    @classmethod
    def from_list(cls, file_name: str, page_numbers: List[int]) -> 'PageReference':
        """
        Create PageReference with multiple pages for one file

        Args:
            file_name: Name of the document file
            page_numbers: List of page numbers

        Returns:
            PageReference with grouped pages

        Example:
            >>> PageReference.from_list("report.pdf", [1, 3, 5])
            PageReference(file_name="report.pdf", page_number=[1, 3, 5])
        """
        if not page_numbers:
            raise ValueError("page_numbers cannot be empty")

        sorted_pages = sorted(set(page_numbers))  # Remove duplicates and sort

        if len(sorted_pages) == 1:
            return cls(file_name=file_name, page_number=sorted_pages[0])
        return cls(file_name=file_name, page_number=sorted_pages)

    @staticmethod
    def group_by_file(refs: List['PageReference']) -> List['PageReference']:
        """
        Group page references by file name

        Input: [
            PageReference("file1.pdf", 1),
            PageReference("file1.pdf", 3),
            PageReference("file2.pdf", 2)
        ]

        Output: [
            PageReference("file1.pdf", [1, 3]),
            PageReference("file2.pdf", 2)
        ]

        Args:
            refs: List of PageReference objects (potentially ungrouped)

        Returns:
            List of PageReference objects grouped by file
        """
        if not refs:
            return []

        # Group by file
        by_file: Dict[str, List[int]] = {}
        for ref in refs:
            file_name = ref.file_name

            if file_name not in by_file:
                by_file[file_name] = []

            # Handle both single int and list
            if isinstance(ref.page_number, list):
                by_file[file_name].extend(ref.page_number)
            else:
                by_file[file_name].append(ref.page_number)

        # Create grouped references
        grouped = []
        for file_name in sorted(by_file.keys()):  # Sort files alphabetically
            pages = by_file[file_name]
            unique_pages = sorted(set(pages))  # Remove duplicates and sort

            if len(unique_pages) == 1:
                grouped.append(PageReference(file_name, unique_pages[0]))
            else:
                grouped.append(PageReference(file_name, unique_pages))

        return grouped

    @staticmethod
    def format_references(refs: List['PageReference']) -> str:
        """
        Format list of page references for human-readable display

        Example output: "file1.pdf: p.1,3,5 | file2.pdf: p.2,4"

        Args:
            refs: List of PageReference objects

        Returns:
            Formatted string representation
        """
        if not refs:
            return "No page references"

        # Group first
        grouped = PageReference.group_by_file(refs)

        # Format as "file1.pdf: p.1,3,5 | file2.pdf: p.2,4"
        parts = []
        for ref in grouped:
            if isinstance(ref.page_number, list):
                pages_str = ",".join(map(str, ref.page_number))
            else:
                pages_str = str(ref.page_number)
            parts.append(f"{ref.file_name}: p.{pages_str}")

        return " | ".join(parts)

    @staticmethod
    def from_dict_list(ref_dicts: List[Dict[str, Any]]) -> List['PageReference']:
        """
        Convert list of dictionaries to PageReference objects

        Handles multiple formats:
        1. [{"file_name": "a.pdf", "page_number": 1}, ...]
        2. [{"file_name": "a.pdf", "page_number": [1,3,5]}, ...]

        Args:
            ref_dicts: List of dictionaries with file_name and page_number

        Returns:
            List of PageReference objects
        """
        if not ref_dicts:
            return []

        refs = []
        for ref_dict in ref_dicts:
            file_name = ref_dict.get('file_name')
            page_number = ref_dict.get('page_number')

            if file_name and page_number is not None:
                refs.append(PageReference(file_name, page_number))

        return refs

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert PageReference to dictionary

        Returns:
            Dictionary representation
        """
        return {
            'file_name': self.file_name,
            'page_number': self.page_number
        }


@dataclass(frozen=True)
class ConfidenceScore:
    """Confidence scores from different sources"""
    di_confidence: float  # Document Intelligence OCR confidence
    gpt_confidence: float  # GPT extraction confidence

    def __post_init__(self):
        if not (0 <= self.di_confidence <= 1):
            raise ValueError(f"Invalid DI confidence: {self.di_confidence}")
        if not (0 <= self.gpt_confidence <= 1):
            raise ValueError(f"Invalid GPT confidence: {self.gpt_confidence}")

    @property
    def average_confidence(self) -> float:
        return (self.di_confidence + self.gpt_confidence) / 2


@dataclass(frozen=True)
class DateRange:
    """Represents a period of time"""
    start_date: datetime
    end_date: Optional[datetime] = None

    def __post_init__(self):
        if self.end_date and self.start_date > self.end_date:
            raise ValueError("Start date must be before end date")

    def is_ongoing(self) -> bool:
        return self.end_date is None


class PerformanceLevel(Enum):
    """Ability to perform an activity"""
    CAN_PERFORM = "can"
    CANNOT_PERFORM = "cannot"
    PARTIALLY = "partially"
    NOT_STATED = "not_stated"


class ConsultationType(Enum):
    """Type of medical consultation"""
    REGULAR_TREATER = "regular_treater"
    ONE_OFF = "one_off"
    UNKNOWN = "unknown"