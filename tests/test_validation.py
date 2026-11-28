
import json
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from schemas import TextAnalysis
from main import process_text


valid_data = {
    "summary": "Test summary",
    "category": "technology",
    "sentiment": "neutral",
    "key_points": [
        "First point",
        "Second point",
        "Third point",
    ],
    "final_answer": "Test answer",
}


def test_invalid_json():
    raw_response = '{"summary": "Test",}'

    with pytest.raises(json.JSONDecodeError):
        json.loads(raw_response)


def test_missing_field():
    data = valid_data.copy()
    del data["category"]

    with pytest.raises(ValidationError):
        TextAnalysis.model_validate(data)


def test_wrong_type():
    data = valid_data.copy()
    data["key_points"] = "Not a list"

    with pytest.raises(ValidationError):
        TextAnalysis.model_validate(data)


def test_fallback_after_invalid_json():
    llm = Mock()

    llm.generate.side_effect = [
        "This is not JSON",
        json.dumps(valid_data),
    ]

    result = process_text(
        llm,
        "Test source text",
        max_retries=1,
    )

    assert result is not None
    assert result.summary == valid_data["summary"]
    assert llm.generate.call_count == 2

    second_prompt = llm.generate.call_args_list[1].args[1]

    assert "Previous validation error" in second_prompt
    assert "valid JSON" in second_prompt


def test_fallback_after_missing_field():
    llm = Mock()

    invalid_data = valid_data.copy()
    del invalid_data["category"]

    llm.generate.side_effect = [
        json.dumps(invalid_data),
        json.dumps(valid_data),
    ]

    result = process_text(
        llm,
        "Test source text",
        max_retries=1,
    )

    assert result is not None
    assert result.category == "technology"
    assert llm.generate.call_count == 2

    second_prompt = llm.generate.call_args_list[1].args[1]

    assert "Previous validation error" in second_prompt
