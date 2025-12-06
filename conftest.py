"""
Pytest configuration and fixtures.
"""
import pytest
import json
from pathlib import Path
from unittest.mock import Mock, MagicMock, AsyncMock
import sys
import os

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from smart_qa import LLMClient


@pytest.fixture
def mock_genai():
    """Mock the Google Generative AI module."""
    mock = Mock()
    mock.configure = Mock()
    
    # Create mock model
    mock_model = Mock()
    mock_response = Mock()
    mock_response.text = "Mocked response"
    mock_model.generate_content = Mock(return_value=mock_response)
    mock.GenerativeModel = Mock(return_value=mock_model)
    
    return mock


@pytest.fixture
def sample_text():
    """Load sample text from file."""
    data_dir = Path(__file__).parent / "data"
    sample_file = data_dir / "sample.txt"
    return sample_file.read_text()


@pytest.fixture
def sample_entities_response():
    """Sample entities extraction response."""
    return {
        "People": ["John Doe", "Jane Smith"],
        "Dates": ["2023-01-15", "March 2022"],
        "Locations": ["New York", "London"]
    }


@pytest.fixture
def llm_client_mock(mock_genai, monkeypatch):
    """Create a mock LLMClient instance."""
    monkeypatch.setattr('google.generativeai', mock_genai)
    
    # Mock environment variable
    monkeypatch.setenv('GOOGLE_API_KEY', 'test_key')
    
    client = LLMClient()
    client.model = mock_genai.GenerativeModel.return_value
    return client