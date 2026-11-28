import pytest
from pydantic import ValidationError

from schemas import RequestClassification, TextAnalysis
from chain.schemas import (
    ChainClassification,
    GeneratedAnswer,
    MeaningExtraction,
    SelfCheckResult,
    StructuredRequest,
)


def test_text_analysis_accepts_valid_data(valid_text_analysis_data):
    result = TextAnalysis.model_validate(valid_text_analysis_data)

    assert result.category == "technology"
    assert len(result.key_points) == 3


@pytest.mark.parametrize(
    "field,value",
    [
        ("category", "finance"),
        ("sentiment", "unknown"),
        ("key_points", "not a list"),
        ("summary", ""),
    ],
)
def test_text_analysis_rejects_invalid_fields(valid_text_analysis_data, field, value):
    data = valid_text_analysis_data.copy()
    data[field] = value

    with pytest.raises(ValidationError):
        TextAnalysis.model_validate(data)


def test_text_analysis_rejects_missing_field(valid_text_analysis_data):
    data = valid_text_analysis_data.copy()
    del data["category"]

    with pytest.raises(ValidationError):
        TextAnalysis.model_validate(data)


def test_text_analysis_rejects_extra_field(valid_text_analysis_data):
    data = {**valid_text_analysis_data, "unexpected": True}

    with pytest.raises(ValidationError):
        TextAnalysis.model_validate(data)


def test_request_classification_accepts_valid_data(valid_classification_data):
    result = RequestClassification.model_validate(valid_classification_data)

    assert result.category == "support"
    assert result.intent == "recover_account_access"


def test_request_classification_rejects_unknown_category():
    with pytest.raises(ValidationError):
        RequestClassification(category="unknown", intent="test")


def test_chain_schemas_accept_valid_data(valid_meaning_data, valid_structured_request_data):
    meaning = MeaningExtraction.model_validate(valid_meaning_data)
    classification = ChainClassification(category="support", intent="recover_account_access")
    structured = StructuredRequest.model_validate(valid_structured_request_data)
    answer = GeneratedAnswer(final_answer="Please reset your password.")
    check = SelfCheckResult(
        is_consistent=True,
        important_details_preserved=True,
        issues=[],
        approved=True,
    )

    assert meaning.user_goal == "Restore account access urgently."
    assert classification.category == structured.category
    assert answer.final_answer
    assert check.approved


def test_chain_classification_rejects_unknown_category():
    with pytest.raises(ValidationError):
        ChainClassification(category="unknown", intent="test")
