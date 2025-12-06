"""
Smart QA Library - Production-ready AI client for document Q&A.
"""

from .client import LLMClient
from .custom_exceptions import (
    LLMAPIError, AuthenticationError, RateLimitError, 
    InvalidResponseError, CacheError
)

__version__ = "1.0.0"
__all__ = [
    "LLMClient",
    "LLMAPIError",
    "AuthenticationError",
    "RateLimitError",
    "InvalidResponseError",
    "CacheError"
]