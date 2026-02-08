"""
Custom domain exceptions
"""


class DomainException(Exception):
    """Base exception for domain errors"""
    pass


class InvalidDocumentException(DomainException):
    """Raised when document is invalid or corrupted"""
    pass


class ExtractionException(DomainException):
    """Raised when extraction fails"""
    pass


class ValidationException(DomainException):
    """Raised when data validation fails"""
    pass


class UnsupportedDocumentTypeException(DomainException):
    """Raised when document type is not supported"""
    pass


class InsufficientConfidenceException(DomainException):
    """Raised when extraction confidence is too low"""
    def __init__(self, confidence: float, threshold: float):
        super().__init__(
            f"Confidence {confidence:.2f} below threshold {threshold:.2f}"
        )
        self.confidence = confidence
        self.threshold = threshold