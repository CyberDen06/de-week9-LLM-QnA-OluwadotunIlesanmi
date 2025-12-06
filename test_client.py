"""
Unit tests for LLMClient.
"""
import pytest
import json
from unittest.mock import Mock, patch, call
import os

from smart_qa import LLMClient
from smart_qa.custom_exceptions import (
    LLMAPIError, AuthenticationError, InvalidResponseError
)


class TestLLMClientInitialization:
    """Test LLMClient initialization."""
    
    def test_init_without_api_key(self, monkeypatch):
        """Test initialization without API key raises AuthenticationError."""
        monkeypatch.delenv('GOOGLE_API_KEY', raising=False)
        with pytest.raises(AuthenticationError):
            LLMClient()
    
    def test_init_with_api_key(self, mock_genai, monkeypatch):
        """Test successful initialization with API key."""
        monkeypatch.setenv('GOOGLE_API_KEY', 'test_key')
        monkeypatch.setattr('google.generativeai', mock_genai)
        
        client = LLMClient()
        assert client.model is not None
        mock_genai.configure.assert_called_once_with(api_key='test_key')


class TestSummarizeMethod:
    """Test summarize method."""
    
    def test_summarize_success(self, llm_client_mock, sample_text):
        """Test successful summarization."""
        llm_client_mock.model.generate_content.return_value.text = "Mocked summary"
        
        result = llm_client_mock.summarize(sample_text)
        
        assert result == "Mocked summary"
        llm_client_mock.model.generate_content.assert_called_once()
    
    def test_summarize_caching(self, llm_client_mock, sample_text):
        """Test that summarize uses caching."""
        llm_client_mock.model.generate_content.return_value.text = "Mocked summary"
        
        # First call should hit API
        result1 = llm_client_mock.summarize(sample_text)
        assert result1 == "Mocked summary"
        assert llm_client_mock.model.generate_content.call_count == 1
        
        # Second call with same input should use cache
        result2 = llm_client_mock.summarize(sample_text)
        assert result2 == "Mocked summary"
        assert llm_client_mock.model.generate_content.call_count == 1  # No additional call
    
    def test_summarize_different_texts(self, llm_client_mock):
        """Test caching with different texts."""
        llm_client_mock.model.generate_content.return_value.text = "Mocked summary"
        
        text1 = "First text"
        text2 = "Second text"
        
        llm_client_mock.summarize(text1)
        llm_client_mock.summarize(text2)
        
        assert llm_client_mock.model.generate_content.call_count == 2
    
    def test_summarize_error(self, llm_client_mock, sample_text):
        """Test summarization error handling."""
        llm_client_mock.model.generate_content.side_effect = Exception("API Error")
        
        with pytest.raises(LLMAPIError):
            llm_client_mock.summarize(sample_text)


class TestAskMethod:
    """Test ask method."""
    
    def test_ask_success(self, llm_client_mock, sample_text):
        """Test successful question answering."""
        context = sample_text
        question = "Where did John travel?"
        
        llm_client_mock.model.generate_content.return_value.text = "John traveled from New York to London."
        
        result = llm_client_mock.ask(context, question)
        
        assert "New York" in result or "London" in result
        llm_client_mock.model.generate_content.assert_called_once()
    
    def test_ask_caching(self, llm_client_mock, sample_text):
        """Test that ask uses caching."""
        context = sample_text
        question = "Where did John travel?"
        
        llm_client_mock.model.generate_content.return_value.text = "Mocked answer"
        
        # First call
        result1 = llm_client_mock.ask(context, question)
        assert result1 == "Mocked answer"
        assert llm_client_mock.model.generate_content.call_count == 1
        
        # Second call with same inputs
        result2 = llm_client_mock.ask(context, question)
        assert result2 == "Mocked answer"
        assert llm_client_mock.model.generate_content.call_count == 1
    
    def test_ask_different_questions(self, llm_client_mock, sample_text):
        """Test caching with different questions."""
        context = sample_text
        
        llm_client_mock.model.generate_content.return_value.text = "Mocked answer"
        
        llm_client_mock.ask(context, "Question 1")
        llm_client_mock.ask(context, "Question 2")
        
        assert llm_client_mock.model.generate_content.call_count == 2


class TestExtractEntitiesMethod:
    """Test extract_entities method."""
    
    def test_extract_entities_success(self, llm_client_mock, sample_text, sample_entities_response):
        """Test successful entity extraction."""
        json_response = json.dumps(sample_entities_response)
        llm_client_mock.model.generate_content.return_value.text = json_response
        
        result = llm_client_mock.extract_entities(sample_text)
        
        assert result == sample_entities_response
        assert isinstance(result, dict)
        assert "People" in result
        assert "Dates" in result
        assert "Locations" in result
    
    def test_extract_entities_with_markdown(self, llm_client_mock, sample_text, sample_entities_response):
        """Test entity extraction with markdown formatting."""
        json_str = json.dumps(sample_entities_response)
        markdown_response = f"```json\n{json_str}\n```"
        llm_client_mock.model.generate_content.return_value.text = markdown_response
        
        result = llm_client_mock.extract_entities(sample_text)
        
        assert result == sample_entities_response
    
    def test_extract_entities_invalid_json(self, llm_client_mock, sample_text):
        """Test entity extraction with invalid JSON."""
        llm_client_mock.model.generate_content.return_value.text = "Not a JSON"
        
        with pytest.raises(InvalidResponseError):
            llm_client_mock.extract_entities(sample_text)
    
    def test_extract_entities_missing_keys(self, llm_client_mock, sample_text):
        """Test entity extraction with missing keys."""
        invalid_response = {"People": ["John"], "Dates": ["2023"]}  # Missing Locations
        llm_client_mock.model.generate_content.return_value.text = json.dumps(invalid_response)
        
        with pytest.raises(InvalidResponseError):
            llm_client_mock.extract_entities(sample_text)
    
    def test_extract_entities_empty_lists(self, llm_client_mock):
        """Test entity extraction with empty text."""
        empty_response = {
            "People": [],
            "Dates": [],
            "Locations": []
        }
        llm_client_mock.model.generate_content.return_value.text = json.dumps(empty_response)
        
        result = llm_client_mock.extract_entities("")
        
        assert result == empty_response


class TestCacheManagement:
    """Test cache management."""
    
    def test_clear_cache(self, llm_client_mock, sample_text):
        """Test clearing cache."""
        llm_client_mock.model.generate_content.return_value.text = "Mocked summary"
        
        # First call - populate cache
        result1 = llm_client_mock.summarize(sample_text)
        assert llm_client_mock.model.generate_content.call_count == 1
        
        # Clear cache
        llm_client_mock.clear_cache()
        
        # Second call after clearing cache
        result2 = llm_client_mock.summarize(sample_text)
        assert llm_client_mock.model.generate_content.call_count == 2


class TestRetryLogic:
    """Test retry logic."""
    
    def test_retry_on_failure(self, llm_client_mock, sample_text):
        """Test retry on API failure."""
        # First call fails, second succeeds
        llm_client_mock.model.generate_content.side_effect = [
            Exception("First failure"),
            Mock(text="Successful response")
        ]
        
        result = llm_client_mock.summarize(sample_text)
        
        assert result == "Successful response"
        assert llm_client_mock.model.generate_content.call_count == 2
    
    def test_max_retries_exceeded(self, llm_client_mock, sample_text):
        """Test that max retries are respected."""
        llm_client_mock.model.generate_content.side_effect = Exception("Always fails")
        
        with pytest.raises(LLMAPIError):
            llm_client_mock.summarize(sample_text)
        
        assert llm_client_mock.model.generate_content.call_count == 3  # Initial + 2 retries