"""
Custom exceptions for the smart_qa library.
"""

class LLMAPIError(Exception):
    """Base exception for LLM API errors."""
    pass

class AuthenticationError(LLMAPIError):
    """Raised when API authentication fails."""
    pass

class RateLimitError(LLMAPIError):
    """Raised when rate limit is exceeded."""
    pass

class InvalidResponseError(LLMAPIError):
    """Raised when the API returns an invalid response."""
    pass

class CacheError(Exception):
    """Raised when cache operations fail."""
    pass