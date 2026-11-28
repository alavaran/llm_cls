
import logging

logger = logging.getLogger(__name__)


FALLBACK_INSTRUCTION = """
Your previous response did not satisfy the required output format.

Please regenerate the response carefully.

Requirements:
- Follow the requested output structure exactly.
- Include every required field.
- Do not add any fields that were not requested.
- Return only valid JSON.
- Do not include Markdown code blocks.
- Do not include explanations outside the JSON.
"""


def build_fallback_prompt(
    original_prompt: str,
    error_message: str,
) -> str:
    """
    Build an improved prompt after an invalid model response.
    """

    logger.warning(
        "Building fallback prompt. Validation error: %s",
        error_message,
    )

    return f"""
{original_prompt}

{FALLBACK_INSTRUCTION}

Previous validation error:
{error_message}
"""
