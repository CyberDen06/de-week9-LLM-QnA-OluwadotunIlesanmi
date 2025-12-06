Smart QA Library

A production-ready, optimized AI client for document Q&A with Google Gemini API.

Features

- Text Summarization: Quickly summarize long documents
- **Question Answering**: Answer questions based on provided context
- **Entity Extraction**: Extract structured data (People, Dates, Locations) as JSON
- **Intelligent Caching**: LRU caching to reduce API costs and improve performance
- **Error Resilience**: Automatic retries with exponential backoff
- **Structured Output**: Guaranteed JSON output from entity extraction
- **CLI Interface**: Command-line interface for easy use
- **Comprehensive Testing**: 100% test coverage with mocked API calls

## Installation

1. Install Poetry if you haven't already:
```bash
curl -sSL https://install.python-poetry.org | python3 -