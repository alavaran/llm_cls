import json

from pydantic import ValidationError

from chain.schemas import StructuredRequest, GeneratedAnswer


ANSWER_SYSTEM_PROMPT = """
You are a helpful customer support assistant.

Your task is to generate a response based on the original user message
and its structured representation.

Rules:
- Address the user's actual goal.
- Use all relevant important details.
- Respect the user's constraints.
- Do not invent facts or claim actions have been completed.
- Provide practical and relevant guidance.
- Keep the response clear and concise.
- If feedback from a previous check is provided, fix all identified issues.
- Return only valid JSON.
- Do not use Markdown code blocks.

Required JSON structure:
{
    "final_answer": "Your response here"
}
"""


def generate_chain_answer(
    llm,
    original_text: str,
    structured_request: StructuredRequest,
    feedback: list[str] | None = None,
    max_retries: int = 2,
) -> GeneratedAnswer | None:

    feedback_text = ""

    if feedback:
        feedback_text = f"""
The previous answer was rejected by the self-check.

Issues that must be fixed:
{json.dumps(feedback, indent=4)}

Generate an improved answer that addresses all these issues.
"""

    user_prompt = f"""
Original user message:

{original_text}

Structured request extracted from previous pipeline stages:

{structured_request.model_dump_json(indent=4)}

Generate a response using both the original message and structured request.

{feedback_text}
"""

    for attempt in range(max_retries + 1):
        try:
            raw_response = llm.generate(
                ANSWER_SYSTEM_PROMPT,
                user_prompt,
            )

            if not raw_response:
                continue

            data = json.loads(raw_response)

            return GeneratedAnswer.model_validate(data)

        except (json.JSONDecodeError, ValidationError) as error:
            print(
                f"Answer generation failed "
                f"(attempt {attempt + 1}): {error}"
            )

    return None
