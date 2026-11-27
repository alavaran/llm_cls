
from chain.schemas import (
    MeaningExtraction,
    ChainClassification,
    StructuredRequest,
)


def build_structured_request(
    meaning: MeaningExtraction,
    classification: ChainClassification,
) -> StructuredRequest:

    return StructuredRequest(
        main_idea=meaning.main_idea,
        user_goal=meaning.user_goal,
        category=classification.category,
        intent=classification.intent,
        important_details=meaning.important_details,
        constraints=meaning.constraints,
    )
