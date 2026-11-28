
# LLM Processing Pipeline

A modular Python application for intelligent text processing using Large Language Models (LLMs).

The project demonstrates structured text analysis, request classification, response generation, multi-step LLM workflows, Pydantic validation, retry mechanisms, and automated testing.

## Features

- **Text Analysis** — generates structured summaries, categories, sentiment, key points, and final answers.
- **Request Classification & Routing** — identifies request categories and generates context-aware responses.
- **Multi-step LLM Chain** — extracts meaning, classifies requests, builds structured data, generates answers, and performs self-checking.
- **Demo Mode** — processes predefined scenarios and saves results as JSON.
- **Reliability** — API retries, fallback prompts, response validation, and error handling.
- **Testing** — automated pytest suite with mocked LLM responses.

## Tech Stack

- Python 3.14
- OpenAI Python SDK
- DeepSeek API
- Pydantic
- python-dotenv
- pytest

## Project Structure

```text
llm/
├── chain/
│   ├── meaning_extractor.py
│   ├── chain_classifier.py
│   ├── structured_builder.py
│   ├── answer_generator.py
│   ├── self_checker.py
│   ├── pipeline.py
│   └── schemas.py
├── examples/
│   ├── text_analysis/
│   ├── requests/
│   └── chain/
├── tests/
├── outputs/
├── llm_client.py
├── llm_recovery.py
├── classifier.py
├── router.py
├── response_generator.py
├── request_pipeline.py
├── demo_runner.py
├── prompts.py
├── schemas.py
├── main.py
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/alavaran/llm_cls.git
cd llm_cls
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements-dev.txt
```

## Configuration

Create your `.env` file using the example:

```powershell
Copy-Item .env.example .env
```

Open `.env` and configure your API credentials:

```env
DEEPSEEK_API_KEY=your_api_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
```

Never commit your real API key.

## Usage

Start the application:

```bash
python main.py
```

Available modes:

| Option | Description |
|---|---|
| 1 | Text Analysis |
| 2 | Request Classification & Routing |
| 3 | Multi-step LLM Chain |
| 4 | Run Demo Scenarios |
| 0 | Exit |

## Demo Scenarios

The project includes predefined text inputs covering:

- Cloud storage
- Cybersecurity
- E-commerce recommendation systems
- Inflation and monetary policy
- Sleep research
- Customer support requests
- Customer complaints and feedback
- Sales inquiries

Run the demo directly:

```bash
python demo_runner.py
```

Generated JSON results are saved in the `outputs/` directory.

## Testing

Run the automated test suite:

```bash
pytest -v
```

Tests cover:

- Pydantic schema validation
- Text processing pipeline
- Request classification and routing
- Multi-step chain stages
- API retry behavior
- Fallback prompt generation

The tests use mocked LLM responses and do not require live API calls.

## Reliability

The application includes:

- Exponential backoff for temporary API errors
- Retry handling for empty responses
- Maximum response length protection
- JSON parsing and Pydantic validation
- Fallback prompts after invalid LLM output
- Multi-step answer self-checking

## Limitations

This is an educational mini-product designed to demonstrate LLM application architecture.

It is not a production-ready service. Output quality depends on the underlying model, prompts, and input data. Self-checking is model-based and does not guarantee factual correctness.

