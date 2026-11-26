
from llm_client import LLMClient
from classifier import classify_request
from response_generator import generate_response


def process_request(llm: LLMClient, text: str) -> dict | None:
    """
    Classifies a user request and generates an appropriate response.
    """

    if not text or not text.strip():
        print("Error: Input text is empty.")
        return None

    # Step 1: Classification
    classification = classify_request(llm, text)

    if classification is None:
        print("Error: Request classification failed.")
        return None

    # Step 2: Response generation
    response = generate_response(
        llm=llm,
        text=text,
        classification=classification,
    )

    if response is None:
        print("Error: Response generation failed.")
        return None

    # Step 3: Build result
    result = {
        "input": text,
        "category": classification.category,
        "intent": classification.intent,
        "response": response,
    }

    return result
