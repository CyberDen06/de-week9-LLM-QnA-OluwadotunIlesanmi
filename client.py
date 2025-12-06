"""
Main LLMClient implementation with caching and error handling.
"""
import os
import json
import logging
import functools
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional, Callable
from datetime import datetime

import google.generativeai as genai
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from .custom_exceptions import (
    LLMAPIError, AuthenticationError, RateLimitError, InvalidResponseError
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Cache:
    """Cache implementation with both in-memory and persistent storage."""
    
    def __init__(self, cache_dir: str = ".cache", max_size: int = 128):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.max_size = max_size
        self.memory_cache = {}
        
    def _get_cache_key(self, method: str, *args, **kwargs) -> str:
        """Generate a unique cache key from method and arguments."""
        key_str = f"{method}:{str(args)}:{str(sorted(kwargs.items()))}"
        return hashlib.sha256(key_str.encode()).hexdigest()
    
    def _get_cache_path(self, key: str) -> Path:
        """Get file path for cache key."""
        return self.cache_dir / f"{key}.json"
    
    def get(self, method: str, *args, **kwargs) -> Optional[Any]:
        """Retrieve from cache if exists."""
        key = self._get_cache_key(method, *args, **kwargs)
        
        # Check memory cache first
        if key in self.memory_cache:
            logger.info(f"Cache hit (memory): {method}")
            return self.memory_cache[key]
        
        # Check disk cache
        cache_file = self._get_cache_path(key)
        if cache_file.exists():
            try:
                with open(cache_file, 'r') as f:
                    data = json.load(f)
                    # Store in memory cache for faster access
                    self.memory_cache[key] = data['result']
                    logger.info(f"Cache hit (disk): {method}")
                    return data['result']
            except (json.JSONDecodeError, IOError) as e:
                logger.warning(f"Failed to read cache file: {e}")
        
        logger.info(f"Cache miss: {method}")
        return None
    
    def set(self, method: str, result: Any, *args, **kwargs) -> None:
        """Store result in cache."""
        key = self._get_cache_key(method, *args, **kwargs)
        
        # Update memory cache
        self.memory_cache[key] = result
        
        # Manage memory cache size
        if len(self.memory_cache) > self.max_size:
            # Remove oldest item (simplistic LRU)
            first_key = next(iter(self.memory_cache))
            del self.memory_cache[first_key]
        
        # Update disk cache
        cache_file = self._get_cache_path(key)
        try:
            data = {
                'method': method,
                'timestamp': datetime.now().isoformat(),
                'result': result
            }
            with open(cache_file, 'w') as f:
                json.dump(data, f, indent=2)
        except IOError as e:
            logger.warning(f"Failed to write cache file: {e}")
    
    def clear(self) -> None:
        """Clear all cache entries."""
        self.memory_cache.clear()
        if self.cache_dir.exists():
            for cache_file in self.cache_dir.glob("*.json"):
                try:
                    cache_file.unlink()
                except IOError as e:
                    logger.warning(f"Failed to delete cache file {cache_file}: {e}")
        logger.info("Cache cleared successfully")


def retry_on_error(
    max_retries: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 10.0
):
    """
    Decorator for retrying failed API calls with exponential backoff.
    """
    def decorator(func: Callable) -> Callable:
        @retry(
            stop=stop_after_attempt(max_retries),
            wait=wait_exponential(multiplier=1, min=min_wait, max=max_wait),
            retry=retry_if_exception_type((LLMAPIError, RateLimitError)),
            reraise=True
        )
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        return wrapper
    return decorator


def cached_method(method_name: str = None):
    """
    Decorator for caching method results.
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            if method_name is None:
                name = func.__name__
            else:
                name = method_name
            
            # Try to get from cache
            result = self.cache.get(name, *args, **kwargs)
            if result is not None:
                return result
            
            # Call the actual method
            result = func(self, *args, **kwargs)
            
            # Store in cache
            self.cache.set(name, result, *args, **kwargs)
            return result
        return wrapper
    return decorator


class LLMClient:
    """Main client for interacting with Google Gemini API."""
    
    def __init__(self, model_name: str = "gemini-pro", cache_dir: str = ".cache"):
        """Initialize the LLM client."""
        load_dotenv()
        
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise AuthenticationError(
                "GOOGLE_API_KEY not found in environment variables. "
                "Please set it in your .env file."
            )
        
        try:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(model_name)
            self.cache = Cache(cache_dir)
            logger.info(f"LLMClient initialized with model: {model_name}")
        except Exception as e:
            raise AuthenticationError(f"Failed to initialize Gemini API: {e}")
    
    @cached_method("summarize")
    @retry_on_error(max_retries=3)
    def summarize(self, text: str) -> str:
        """
        Summarize the provided text.
        
        Args:
            text: The text to summarize
            
        Returns:
            str: The summary
        """
        prompt = f"""Please provide a concise summary of the following text:
        
        {text}
        
        Summary:"""
        
        try:
            logger.info(f"Generating summary for text of length: {len(text)}")
            response = self.model.generate_content(prompt)
            summary = response.text.strip()
            logger.info(f"Summary generated successfully")
            return summary
        except Exception as e:
            logger.error(f"Error generating summary: {e}")
            raise LLMAPIError(f"Failed to generate summary: {e}")
    
    @cached_method("ask")
    @retry_on_error(max_retries=3)
    def ask(self, context: str, question: str) -> str:
        """
        Answer a question based ONLY on the provided context.
        
        Args:
            context: The context to base the answer on
            question: The question to answer
            
        Returns:
            str: The answer
        """
        prompt = f"""Based ONLY on the following context, answer the question.
        If the answer cannot be found in the context, say "I cannot answer based on the provided context."
        
        Context: {context}
        
        Question: {question}
        
        Answer:"""
        
        try:
            logger.info(f"Answering question: {question}")
            response = self.model.generate_content(prompt)
            answer = response.text.strip()
            logger.info(f"Answer generated successfully")
            return answer
        except Exception as e:
            logger.error(f"Error answering question: {e}")
            raise LLMAPIError(f"Failed to answer question: {e}")
    
    @retry_on_error(max_retries=3)
    def extract_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract key entities (People, Dates, Locations) from the text.
        
        Args:
            text: The text to extract entities from
            
        Returns:
            dict: A dictionary with People, Dates, and Locations as keys
        """
        prompt = f"""Extract the following entities from the text and return ONLY a valid JSON object:
        - People: List of person names mentioned
        - Dates: List of dates mentioned (in any format)
        - Locations: List of locations mentioned
        
        Return format:
        {{
            "People": ["name1", "name2", ...],
            "Dates": ["date1", "date2", ...],
            "Locations": ["location1", "location2", ...]
        }}
        
        If no entities are found for a category, return an empty list.
        
        Text: {text}
        
        JSON:"""
        
        try:
            logger.info(f"Extracting entities from text of length: {len(text)}")
            response = self.model.generate_content(prompt)
            response_text = response.text.strip()
            
            # Clean the response - remove markdown formatting
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
            if response_text.startswith("```"):
                response_text = response_text[3:]
            
            response_text = response_text.strip()
            
            # Parse JSON
            try:
                entities = json.loads(response_text)
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse JSON, trying to extract JSON from text: {e}")
                # Try to extract JSON from text
                import re
                json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if json_match:
                    entities = json.loads(json_match.group())
                else:
                    raise InvalidResponseError(f"Could not parse JSON from response: {response_text}")
            
            # Validate structure
            required_keys = {"People", "Dates", "Locations"}
            if not all(key in entities for key in required_keys):
                missing = required_keys - set(entities.keys())
                raise InvalidResponseError(f"Missing required keys in response: {missing}")
            
            logger.info(f"Entities extracted successfully")
            return entities
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            raise InvalidResponseError(f"Invalid JSON response from API: {e}")
        except Exception as e:
            if not isinstance(e, InvalidResponseError):
                logger.error(f"Error extracting entities: {e}")
                raise LLMAPIError(f"Failed to extract entities: {e}")
            raise
    
    def clear_cache(self) -> None:
        """Clear all cached results."""
        self.cache.clear()