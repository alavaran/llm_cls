import logging

from chain.meaning_extractor import extract_meaning
from chain.chain_classifier import classify_chain_request
from chain.structured_builder import build_structured_request
from chain.answer_generator import generate_chain_answer
from chain.self_checker import check_chain_answer


logger = logging.getLogger(__name__)


def process_chain(
    llm,
    text: str,
    max_answer_retries: int = 1,
) -> dict | None:

    if not text or not text.strip():
        logger.error("Input text is empty.")
        return None

    # STEP 1: Extract meaning
    logger.info("STEP 1: Extracting meaning")

    meaning = extract_meaning(llm, text)

    if meaning is None:
        logger.error("Meaning extraction failed.")
        return None

    # STEP 2: Classify request
    logger.info("STEP 2: Classifying request")

    classification = classify_chain_request(llm, meaning)

    if classification is None:
        logger.error("Request classification failed.")
        return None

    # STEP 3: Build structured request
    logger.info("STEP 3: Building structured request")

    structured_request = build_structured_request(
        meaning,
        classification,
    )

    # STEP 4 and 5: Generate answer and self-check
    feedback = None
    generated_answer = None
    self_check = None

    for attempt in range(max_answer_retries + 1):

        logger.info(
            "STEP 4: Generating answer (attempt %s)",
            attempt + 1,
        )

        generated_answer = generate_chain_answer(
            llm,
            text,
            structured_request,
            feedback=feedback,
        )

        if generated_answer is None:
            logger.error("Answer generation failed.")
            return None

        logger.info("STEP 5: Checking generated answer")

        self_check = check_chain_answer(
            llm,
            text,
            structured_request,
            generated_answer,
        )

        if self_check is None:
            logger.error("Self-check failed.")
            return None

        if self_check.approved:
            logger.info("Answer approved by self-check.")
            break

        logger.warning(
            "Answer rejected. Issues: %s",
            self_check.issues,
        )

        feedback = self_check.issues

    return {
        "input": text,
        "meaning": meaning.model_dump(),
        "classification": classification.model_dump(),
        "structured_request": structured_request.model_dump(),
        "final_answer": generated_answer.final_answer,
        "self_check": self_check.model_dump(),
        "approved": self_check.approved,
    }