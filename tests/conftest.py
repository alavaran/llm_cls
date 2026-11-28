from unittest.mock import Mock

import pytest


@pytest.fixture
def valid_text_analysis_data():
    return {
        "summary": "Test summary",
        "category": "technology",
        "sentiment": "neutral",
        "key_points": ["First point", "Second point", "Third point"],
        "final_answer": "Test answer",
    }


@pytest.fixture
def valid_classification_data():
    return {"category": "support", "intent": "recover_account_access"}


@pytest.fixture
def valid_meaning_data():
    return {
        "main_idea": "The user cannot access their account.",
        "user_goal": "Restore account access urgently.",
        "important_details": ["The password was recently changed."],
        "constraints": ["Access is urgent."],
    }


@pytest.fixture
def valid_structured_request_data(valid_meaning_data):
    return {
        **valid_meaning_data,
        "category": "support",
        "intent": "recover_account_access",
    }


@pytest.fixture
def llm_mock():
    """A mock LLM client; tests never make real API calls."""
    return Mock()
