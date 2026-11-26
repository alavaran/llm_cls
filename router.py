
from prompts import (
    SUPPORT_RESPONSE_PROMPT,
    FEEDBACK_RESPONSE_PROMPT,
    COMPLAINT_RESPONSE_PROMPT,
    SALES_RESPONSE_PROMPT,
    GENERAL_QUESTION_RESPONSE_PROMPT,
)


ROUTES = {
    "support": SUPPORT_RESPONSE_PROMPT,
    "feedback": FEEDBACK_RESPONSE_PROMPT,
    "complaint": COMPLAINT_RESPONSE_PROMPT,
    "sales": SALES_RESPONSE_PROMPT,
    "general_question": GENERAL_QUESTION_RESPONSE_PROMPT,
}


def get_route(category: str) -> str:
    try:
        return ROUTES[category]
    except KeyError:
        raise ValueError(f"Unknown category: {category}")
