
from llm_recovery import build_fallback_prompt


def test_fallback_prompt_contains_original_prompt():
    original_prompt = "Return JSON with summary and category."
    error_message = "Field category has invalid value."

    result = build_fallback_prompt(
        original_prompt,
        error_message,
    )

    assert original_prompt in result


def test_fallback_prompt_contains_validation_error():
    original_prompt = "Return JSON."
    error_message = "Missing required field: summary."

    result = build_fallback_prompt(
        original_prompt,
        error_message,
    )

    assert error_message in result


def test_fallback_prompt_contains_json_instructions():
    result = build_fallback_prompt(
        "Return JSON.",
        "Invalid JSON.",
    )

    assert "valid JSON" in result
    assert "every required field" in result
    assert "Markdown code blocks" in result
