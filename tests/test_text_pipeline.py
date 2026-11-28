import json
from unittest.mock import Mock

import pytest

from main import process_text


def test_process_text_returns_validated_result(valid_text_analysis_data):
    llm = Mock()
    llm.generate.return_value = json.dumps(valid_text_analysis_data)

    result = process_text(llm, "Some source text", max_retries=0)

    assert result is not None
    assert result.summary == valid_text_analysis_data["summary"]
    llm.generate.assert_called_once()


def test_process_text_retries_with_fallback_after_invalid_json(valid_text_analysis_data):
    llm = Mock()
    llm.generate.side_effect = ["not JSON", json.dumps(valid_text_analysis_data)]

    result = process_text(llm, "Some source text", max_retries=1)

    assert result is not None
    assert llm.generate.call_count == 2
    second_prompt = llm.generate.call_args_list[1].args[1]
    assert "Previous validation error" in second_prompt


def test_process_text_retries_with_fallback_after_schema_error(valid_text_analysis_data):
    llm = Mock()
    invalid_data = valid_text_analysis_data.copy()
    invalid_data.pop("category")
    llm.generate.side_effect = [json.dumps(invalid_data), json.dumps(valid_text_analysis_data)]

    result = process_text(llm, "Some source text", max_retries=1)

    assert result is not None
    assert result.category == "technology"
    assert llm.generate.call_count == 2


def test_process_text_returns_none_when_fallback_also_fails():
    llm = Mock()
    llm.generate.side_effect = ["invalid", "still invalid"]

    result = process_text(llm, "Some source text", max_retries=1)

    assert result is None
    assert llm.generate.call_count == 2


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_process_text_rejects_empty_input(text):
    llm = Mock()

    result = process_text(llm, text)

    assert result is None
    llm.generate.assert_not_called()
