
import json

from pydantic import ValidationError

from chain.schemas import MeaningExtraction, ChainClassification


CLASSIFICATION_SYSTEM_PROMPT = """
You are a request classification component.

Your task is to classify a user's request based on its extracted meaning.

Available categories:
- support: problems requiring assistance or troubleshooting.
- feedback: opinions, suggestions, or positive feedback.
- complaint: dissatisfaction with a product or service.
- sales: pricing, purchasing, subscriptions, or commercial inquiries.
- general_question: informational questions.

Rules:
- Use the extracted meaning to determine the category.
- Do not invent additional context.
- Choose exactly one category.
- Generate a concise intent identifier in snake_case.
- Return only valid JSON.
- Do not use Markdown code blocks.

Required JSON structure:
{
    "category": "support",
    "intent": "recover_account_access"
}
"""


def classify_chain_request(
    llm,
    meaning: MeaningExtraction,
    max_retries: int = 2,
) -> ChainClassification | None:

    user_prompt = f"""
Classify the following extracted request meaning:

{meaning.model_dump_json(indent=4)}
"""

    for attempt in range(max_retries + 1):
        try:
            raw_response = llm.generate(
                CLASSIFICATION_SYSTEM_PROMPT,
                user_prompt,
            )

            if not raw_response:
                continue

            data = json.loads(raw_response)

            return ChainClassification.model_validate(data)

        except (json.JSONDecodeError, ValidationError) as error:
            print(
                f"Classification failed "
                f"(attempt {attempt + 1}): {error}"
            )

    return None
