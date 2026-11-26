
from llm_client import LLMClient
from schemas import RequestClassification
from router import get_route


def generate_response(
    llm: LLMClient,
    text: str,
    classification: RequestClassification,
) -> str | None:

    system_prompt = get_route(classification.category)

    user_prompt = f"""
User message:
{text}

Detected category:
{classification.category}

Detected intent:
{classification.intent}

Generate an appropriate response to the user.
"""

    response = llm.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )

    if not response or not response.strip():
        print("Error: LLM returned an empty response.")
        return None

    return response.strip()
