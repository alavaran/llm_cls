# LLM Pipeline — Intelligent Text Processing

A modular Python application for intelligent text processing using Large Language Models (LLMs). The project demonstrates structured LLM outputs, Pydantic validation, request classification, prompt-based routing, and error handling.

## Overview

The project implements two independent text-processing workflows:

**1. Text Analysis Pipeline**
- Generates concise text summaries.
- Classifies text into predefined categories.
- Determines sentiment.
- Extracts key points.
- Produces structured JSON output.

**2. Request Classification & Routing**
- Classifies incoming user requests.
- Identifies request intent.
- Routes requests to category-specific prompts.
- Generates contextual responses.

## Architecture

```text
llm/
├── examples/                   # Input text examples
├── reports/                    # Prompt comparison report
├── classifier.py               # Request classification
├── experiment.py               # Prompt experiments
├── llm_client.py               # LLM API client
├── main.py                     # Application entry point
├── prompts.py                  # System and user prompts
├── request_pipeline.py         # Request processing pipeline
├── request_runner.py           # Batch request processing
├── response_generator.py       # Response generation
├── router.py                   # Prompt routing
├── schemas.py                  # Pydantic data models
├── test_classifier.py          # Classification tests
├── test_request_pipeline.py    # Pipeline tests
├── test_routing.py             # Routing tests
├── test_schema.py              # Schema tests
├── test_validation.py          # Validation tests
├── requirements.txt            # Dependencies
└── .env.example                # Environment variables template
```

## Tech Stack

- **Python 3.14**
- **DeepSeek API**
- **OpenAI Python SDK**
- **Pydantic v2**
- **python-dotenv**
- **pytest**
- **JSON**

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/alavaran/llm_cls.git
cd llm_cls
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root based on `.env.example`.

```env
DEEPSEEK_API_KEY=your_api_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
```

Replace `your_api_key_here` with your actual API key.

**Never commit your `.env` file or expose API keys in the repository.**

### 5. Run the application

```bash
python main.py
```

The application provides an interactive menu:

- `1` — Run text analysis pipeline.
- `2` — Run request classification and response generation.
- `0` — Exit.

## Example

Input:

```text
How does cloud storage work?
```

Expected classification:

```json
{
    "category": "general_question",
    "intent": "explain_cloud_storage"
}
```

The request is then routed to the corresponding response-generation prompt.

## Validation & Testing

Pydantic models enforce structured output requirements:

- Required fields.
- Allowed category and sentiment values.
- Correct data types.
- Exactly three key points.
- Rejection of unexpected fields.

Run tests:

```bash
python -m pytest -v
```

## Key Engineering Concepts

This project explores several practical LLM engineering concepts:

- Prompt engineering and prompt comparison.
- Structured output generation.
- Pydantic-based schema validation.
- LLM-based request classification.
- Intent detection.
- Prompt-based routing.
- Modular pipeline architecture.
- API integration.
- Automated testing.

## Future Improvements

- More robust retry mechanisms.
- Improved API error handling.
- Logging instead of console output.
- Mock-based testing of LLM failures.
- Semantic validation of generated responses.
- RAG integration.
- Agent-based workflows.

## Project Status

Educational project developed as part of a practical AI Engineering learning roadmap.