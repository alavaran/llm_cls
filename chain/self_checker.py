
import json

from pydantic import ValidationError

from chain.schemas import (
    StructuredRequest,
    GeneratedAnswer,
    SelfCheckResult,
)


SELF_CHECK_SYSTEM_PROMPT = """
You are a quality control component in an LLM pipeline.

Your task is to evaluate a generated answer against the original
user message and its structured representation.

Check the following:

1. Consistency:
- Does the answer contradict the original message?
- Does it contain unsupported claims or invented facts?
- Does it make promises that cannot be guaranteed?

2. Important details:
- Does the answer preserve all relevant important details?
- Does it address the user's primary goal?
- Does it respect the user's constraints?

3. Approval and logical consistency:
- If the answer contains an unsupported guarantee,
  is_consistent must be false.
- If the answer contradicts the original message,
  is_consistent must be false.
- If important details are missing,
  important_details_preserved must be false.
- If issues is not empty, approved must be false.
- If either is_consistent or important_details_preserved
  is false, approved must be false.
- approved can be true only if both checks are true
  and issues is empty.
- All fields must be logically consistent.

Rules:
- Be strict and objective.
- Do not approve answers with unsupported guarantees.
- Return only valid JSON.
- Do not use Markdown code blocks.

Required JSON structure:
{
    "is_consistent": true,
    "important_details_preserved": true,
    "issues": [],
    "approved": true
}
"""


def check_chain_answer(
    llm,
    original_text: str,
    structured_request: StructuredRequest,
    generated_answer: GeneratedAnswer,
    max_retries: int = 2,
) -> SelfCheckResult | None:

    user_prompt = f"""
Original user message:

{original_text}

Structured request:

{structured_request.model_dump_json(indent=4)}

Generated answer:

{generated_answer.model_dump_json(indent=4)}

Evaluate the generated answer.
"""

    for attempt in range(max_retries + 1):
        try:
            raw_response = llm.generate(
                SELF_CHECK_SYSTEM_PROMPT,
                user_prompt,
            )

            if not raw_response:
                continue

            data = json.loads(raw_response)

            return SelfCheckResult.model_validate(data)

        except (json.JSONDecodeError, ValidationError) as error:
            print(
                f"Self-check failed "
                f"(attempt {attempt + 1}): {error}"
            )

    return None
