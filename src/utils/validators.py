"""
Validation utilities
"""
import re
from datetime import datetime
from typing import Optional


def validate_date_format(date_str: str) -> bool:
    """
    Validate date string is in dd/mm/yyyy format

    Args:
        date_str: Date string to validate

    Returns:
        True if valid, False otherwise
    """
    if not date_str:
        return False

    pattern = r'^\d{2}/\d{2}/\d{4}$'
    if not re.match(pattern, date_str):
        return False

    try:
        datetime.strptime(date_str, '%d/%m/%Y')
        return True
    except ValueError:
        return False


def validate_claim_id(claim_id: str) -> bool:
    """
    Validate claim ID format

    Args:
        claim_id: Claim ID to validate

    Returns:
        True if valid, False otherwise
    """
    if not claim_id or len(claim_id) < 5:
        return False

    # Add your specific claim ID validation rules
    return True


def validate_page_number(page_num: int, max_pages: int) -> bool:
    """Validate page number is within document range"""
    return 1 <= page_num <= max_pages


def is_staff_or_sensitive_claim(claim_id: str) -> bool:
    """
    Check if claim is staff or sensitive (Requirement 1.07.01)

    Args:
        claim_id: Claim identifier

    Returns:
        True if staff/sensitive, False otherwise
    """
    # Implement your logic to check if claim is staff/sensitive
    # This might involve database lookup or claim ID pattern matching

    # Example implementation (adjust to your needs):
    staff_prefixes = ['STAFF-', 'EMP-']
    sensitive_markers = ['SENSITIVE', 'CONFIDENTIAL']

    claim_id_upper = claim_id.upper()

    for prefix in staff_prefixes:
        if claim_id_upper.startswith(prefix):
            return True

    for marker in sensitive_markers:
        if marker in claim_id_upper:
            return True

    return False