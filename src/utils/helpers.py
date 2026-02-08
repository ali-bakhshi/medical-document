"""
Helper utilities
"""
import hashlib
from typing import Dict, Any, List, Optional
import json


def calculate_document_hash(content: bytes) -> str:
    """
    Calculate SHA256 hash of document content

    Args:
        content: Document bytes

    Returns:
        Hex string of hash
    """
    return hashlib.sha256(content).hexdigest()


def merge_page_dicts(
        dict1: Dict[int, str],
        dict2: Dict[int, str]
) -> Dict[int, str]:
    """Merge two page dictionaries, preferring dict2 values"""
    merged = dict1.copy()
    merged.update(dict2)
    return merged


def extract_numeric_value(text: str) -> Optional[float]:
    """
    Extract numeric value from text

    Args:
        text: Text containing number (e.g., "175cm", "80kg", "5 feet")

    Returns:
        Numeric value or None
    """
    import re

    # Find first number (integer or decimal)
    match = re.search(r'\d+\.?\d*', text)
    if match:
        try:
            return float(match.group())
        except ValueError:
            return None
    return None


def convert_height_to_cm(value: float, unit: str) -> float:
    """
    Convert height to centimeters

    Args:
        value: Height value
        unit: Unit (cm, m, ft, in)

    Returns:
        Height in centimeters
    """
    unit = unit.lower().strip()

    if unit in ['cm', 'centimeter', 'centimeters']:
        return value
    elif unit in ['m', 'meter', 'meters']:
        return value * 100
    elif unit in ['ft', 'feet', 'foot']:
        return value * 30.48
    elif unit in ['in', 'inch', 'inches']:
        return value * 2.54
    else:
        return value  # Assume cm if unknown


def convert_weight_to_kg(value: float, unit: str) -> float:
    """
    Convert weight to kilograms

    Args:
        value: Weight value
        unit: Unit (kg, lbs, g)

    Returns:
        Weight in kilograms
    """
    unit = unit.lower().strip()

    if unit in ['kg', 'kilogram', 'kilograms']:
        return value
    elif unit in ['lb', 'lbs', 'pound', 'pounds']:
        return value * 0.453592
    elif unit in ['g', 'gram', 'grams']:
        return value / 1000
    else:
        return value  # Assume kg if unknown


def safe_json_loads(json_str: str) -> Optional[Dict]:
    """Safely load JSON, returning None on error"""
    try:
        return json.loads(json_str)
    except (json.JSONDecodeError, TypeError):
        return None


def chunk_list(lst: List, chunk_size: int) -> List[List]:
    """Split list into chunks of specified size"""
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]