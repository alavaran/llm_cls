
import json

from pydantic import ValidationError

from chain.schemas import MeaningExtraction


MEANING_SYSTEM_PROMPT = """
You are a text understanding component in a multi-step LLM pipeline.

Your task is to extract the meaning of the user's message.

Identify:
1. The main idea of the message.
2. The user's primary goal.
3. Important details that may affect the final answer.
4. Explicit constraints, urgency, or limitations.

Rules:
- Do not invent information.
- Preserve important details.
- Distinguish facts from assumptions.
- If no constraints are mentioned, return an empty list.
- Return only valid JSON.
- Do not use Markdown code blocks.

Required JSON structure:
{
    "main_idea": "string",
    "user_goal": "string",
    "important_details": ["string"],
    "constraints": ["string"]
}
"""


def extract_meaning(
    llm,
    text: str,
    max_retries: int = 2,
) -> MeaningExtraction | None:

    if not text or not text.strip():
        return None

    user_prompt = f"""
Analyze the following user message:

{text}
"""

    for attempt in range(max_retries + 1):
        try:
            raw_response = llm.generate(
                MEANING_SYSTEM_PROMPT,
                user_prompt,
            )

            if not raw_response:
                continue

            data = json.loads(raw_response)

            return MeaningExtraction.model_validate(data)

        except (json.JSONDecodeError, ValidationError) as error:
            print(
                f"Meaning extraction failed "
                f"(attempt {attempt + 1}): {error}"
            )

    return None
