
from pydantic import ValidationError

from chain.schemas import (
    MeaningExtraction,
    ChainClassification,
    StructuredRequest,
    GeneratedAnswer,
    SelfCheckResult,
)


def test_meaning_extraction():
    result = MeaningExtraction(
        main_idea="Cannot access account",
        user_goal="Restore account access",
        important_details=["Password was changed"],
        constraints=["Urgent"],
    )

    assert result.user_goal == "Restore account access"


def test_invalid_classification():
    try:
        ChainClassification(
            category="unknown",
            intent="test",
        )
    except ValidationError:
        pass
    else:
        raise AssertionError("Invalid category was accepted")


def test_generated_answer():
    result = GeneratedAnswer(
        final_answer="Please reset your password."
    )

    assert result.final_answer


def test_self_check():
    result = SelfCheckResult(
        is_consistent=True,
        important_details_preserved=True,
        issues=[],
        approved=True,
    )

    assert result.approved


if __name__ == "__main__":
    test_meaning_extraction()
    test_invalid_classification()
    test_generated_answer()
    test_self_check()

    print("All chain schema tests passed!")
