import httpx
import pytest

from unittest.mock import MagicMock, patch
from openai import APIConnectionError

from llm_client import LLMClient


@pytest.fixture
def llm_client():
    """Create LLMClient for tests."""
    return LLMClient()


@pytest.fixture
def mock_success_response():
    """Create a mock successful API response."""
    response = MagicMock()
    response.choices[0].message.content = '{"result": "success"}'
    return response


@pytest.fixture
def connection_error():
    """Create a simulated API connection error."""
    return APIConnectionError(
        request=httpx.Request(
            "POST",
            "https://api.example.com",
        )
    )


def test_retry_after_api_error(
    llm_client,
    mock_success_response,
    connection_error,
):
    """Client retries after temporary API error."""

    with patch.object(
        llm_client.client.chat.completions,
        "create",
        side_effect=[
            connection_error,
            mock_success_response,
        ],
    ) as mock_create, patch("llm_client.time.sleep") as mock_sleep:

        result = llm_client.generate(
            system_prompt="Test system prompt",
            user_prompt="Test user prompt",
            max_retries=1,
        )

    assert result == '{"result": "success"}'
    assert mock_create.call_count == 2
    mock_sleep.assert_called_once_with(1)


def test_retry_exhausted(
    llm_client,
    connection_error,
):
    """Client returns None after all retry attempts fail."""

    with patch.object(
        llm_client.client.chat.completions,
        "create",
        side_effect=connection_error,
    ) as mock_create, patch("llm_client.time.sleep") as mock_sleep:

        result = llm_client.generate(
            system_prompt="Test system prompt",
            user_prompt="Test user prompt",
            max_retries=2,
        )

    assert result is None
    assert mock_create.call_count == 3

    assert mock_sleep.call_count == 2
    assert [call.args[0] for call in mock_sleep.call_args_list] == [1, 2]


def test_response_too_long(
    llm_client,
):
    """Client rejects responses exceeding character limit."""

    response = MagicMock()
    response.choices[0].message.content = "A" * 150

    with patch.object(
        llm_client.client.chat.completions,
        "create",
        return_value=response,
    ) as mock_create:

        result = llm_client.generate(
            system_prompt="Test",
            user_prompt="Test",
            max_retries=0,
            max_response_chars=100,
        )

    assert result is None
    mock_create.assert_called_once()


def test_empty_response(
    llm_client,
):
    """Client retries when API returns an empty response."""

    response = MagicMock()
    response.choices[0].message.content = "   "

    with patch.object(
        llm_client.client.chat.completions,
        "create",
        return_value=response,
    ) as mock_create, patch("llm_client.time.sleep") as mock_sleep:

        result = llm_client.generate(
            system_prompt="Test",
            user_prompt="Test",
            max_retries=1,
        )

    assert result is None
    assert mock_create.call_count == 2
    assert mock_sleep.call_count == 1


@pytest.mark.parametrize(
    "max_retries, expected_calls",
    [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
    ],
)
def test_retry_attempt_count(
    llm_client,
    connection_error,
    max_retries,
    expected_calls,
):
    """Number of API calls matches retry configuration."""

    with patch.object(
        llm_client.client.chat.completions,
        "create",
        side_effect=connection_error,
    ) as mock_create, patch("llm_client.time.sleep"):

        result = llm_client.generate(
            system_prompt="Test",
            user_prompt="Test",
            max_retries=max_retries,
        )

    assert result is None
    assert mock_create.call_count == expected_calls