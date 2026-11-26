
import json

from pydantic import ValidationError

from llm_client import LLMClient
from prompts import (
    CLASSIFICATION_SYSTEM_PROMPT,
    build_classification_prompt,
)
from schemas import RequestClassification


def classify_request(
    llm: LLMClient,
    text: str,
    max_retries: int = 2,
) -> RequestClassification | None:

    user_prompt = build_classification_prompt(text)

    for attempt in range(max_retries + 1):
        response = llm.generate(
            system_prompt=CLASSIFICATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        if not response or not response.strip():
            print("Error: LLM returned an empty response.")
            continue

        try:
            data = json.loads(response)

            result = RequestClassification.model_validate(data)

            return result

        except json.JSONDecodeError as e:
            print(f"Invalid JSON (attempt {attempt + 1}): {e}")

        except ValidationError as e:
            print(
                f"Classification validation failed "
                f"(attempt {attempt + 1}):\n{e}"
            )

        if attempt < max_retries:
            print("Retrying classification...")

    print("Error: Maximum classification attempts reached.")
    return None
