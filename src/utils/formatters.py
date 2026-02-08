"""
Formatting utilities
"""
from typing import Dict, Any, List
from datetime import datetime


def format_date_for_display(date_str: str) -> str:
    """
    Format date string for display

    Args:
        date_str: Date in dd/mm/yyyy format

    Returns:
        Formatted date string
    """
    if not date_str or date_str == "Not stated":
        return "Not stated"

    try:
        dt = datetime.strptime(date_str, '%d/%m/%Y')
        return dt.strftime('%d %B %Y')  # e.g., "15 March 2024"
    except ValueError:
        return date_str


def format_confidence_score(score: float) -> str:
    """Format confidence score as percentage"""
    return f"{score * 100:.1f}%"


def format_page_references(page_numbers: List[int]) -> str:
    """
    Format page numbers for citation

    Args:
        page_numbers: List of page numbers

    Returns:
        Formatted string like "p.1, 3-5, 7"
    """
    if not page_numbers:
        return ""

    sorted_pages = sorted(set(page_numbers))

    # Group consecutive pages
    groups = []
    start = sorted_pages[0]
    end = sorted_pages[0]

    for page in sorted_pages[1:]:
        if page == end + 1:
            end = page
        else:
            if start == end:
                groups.append(str(start))
            else:
                groups.append(f"{start}-{end}")
            start = end = page

    # Add last group
    if start == end:
        groups.append(str(start))
    else:
        groups.append(f"{start}-{end}")

    return "p." + ", ".join(groups)


def truncate_text(text: str, max_length: int = 100) -> str:
    """Truncate text to max length with ellipsis"""
    if len(text) <= max_length:
        return text
    return text[:max_length - 3] + "..."


def format_list_as_bullets(items: List[str], indent: int = 0) -> str:
    """Format list of items as bullet points"""
    indent_str = "  " * indent
    return "\n".join([f"{indent_str}- {item}" for item in items])
