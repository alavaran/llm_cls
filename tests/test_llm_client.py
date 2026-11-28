from unittest.mock import MagicMock, patch

import pytest
from openai import APIConnectionError

from llm_client import LLMClient


@pytest.fixture
def llm_client(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("DEEPSEEK_MODEL", "test-model")
    return LLMClient()


@pytest.fixture
def successful_response():
    response = MagicMock()
    response.choices[0].message.content = '{"result": "success"}'
    return response


@pytest.fixture
def connection_error():
    return APIConnectionError(
        request=MagicMock()
    )


def test_generate_returns_response(llm_client, successful_response):
    with patch.object(
        llm_client.client.chat.completions,
        "create",
        return_value=successful_response,
    ) as create:
        result = llm_client.generate("system", "user", max_retries=0)

    assert result == '{"result": "success"}'
    create.assert_called_once()


def test_generate_retries_after_temporary_api_error(
    llm_client, successful_response, connection_error
):
    with patch.object(
        llm_client.client.chat.completions,
        "create",
        side_effect=[connection_error, successful_response],
    ) as create, patch("llm_client.time.sleep") as sleep:
        result = llm_client.generate("system", "user", max_retries=1)

    assert result == '{"result": "success"}'
    assert create.call_count == 2
    sleep.assert_called_once_with(1)


def test_generate_returns_none_when_retries_exhausted(llm_client, connection_error):
    with patch.object(
        llm_client.client.chat.completions,
        "create",
        side_effect=connection_error,
    ) as create, patch("llm_client.time.sleep") as sleep:
        result = llm_client.generate("system", "user", max_retries=2)

    assert result is None
    assert create.call_count == 3
    assert [call.args[0] for call in sleep.call_args_list] == [1, 2]


@pytest.mark.parametrize(
    "max_retries,expected_calls",
    [(0, 1), (1, 2), (2, 3), (3, 4)],
)
def test_generate_attempt_count(llm_client, connection_error, max_retries, expected_calls):
    with patch.object(
        llm_client.client.chat.completions,
        "create",
        side_effect=connection_error,
    ) as create, patch("llm_client.time.sleep"):
        result = llm_client.generate("system", "user", max_retries=max_retries)

    assert result is None
    assert create.call_count == expected_calls


def test_generate_retries_after_empty_response(llm_client):
    empty = MagicMock()
    empty.choices[0].message.content = "  "
    success = MagicMock()
    success.choices[0].message.content = "valid response"

    with patch.object(
        llm_client.client.chat.completions,
        "create",
        side_effect=[empty, success],
    ) as create, patch("llm_client.time.sleep"):
        result = llm_client.generate("system", "user", max_retries=1)

    assert result == "valid response"
    assert create.call_count == 2


def test_generate_rejects_response_over_character_limit(llm_client):
    response = MagicMock()
    response.choices[0].message.content = "x" * 101

    with patch.object(
        llm_client.client.chat.completions,
        "create",
        return_value=response,
    ) as create:
        result = llm_client.generate(
            "system", "user", max_retries=0, max_response_chars=100
        )

    assert result is None
    create.assert_called_once()
