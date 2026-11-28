from unittest.mock import Mock

import pytest

from chain.schemas import (
    ChainClassification,
    GeneratedAnswer,
    MeaningExtraction,
    SelfCheckResult,
)
from chain.structured_builder import build_structured_request
from chain.pipeline import process_chain


@pytest.fixture
def meaning():
    return MeaningExtraction(
        main_idea="The user cannot access their account.",
        user_goal="Restore account access urgently.",
        important_details=["The password was recently changed."],
        constraints=["Access is urgent."],
    )


@pytest.fixture
def classification():
    return ChainClassification(category="support", intent="recover_account_access")


def test_structured_builder_combines_extracted_data(meaning, classification):
    result = build_structured_request(meaning, classification)

    assert result.main_idea == meaning.main_idea
    assert result.user_goal == meaning.user_goal
    assert result.category == classification.category
    assert result.intent == classification.intent
    assert result.important_details == meaning.important_details
    assert result.constraints == meaning.constraints


def test_process_chain_returns_approved_result(monkeypatch, meaning, classification):
    from chain import pipeline

    generated = GeneratedAnswer(final_answer="Please use password recovery.")
    checked = SelfCheckResult(
        is_consistent=True,
        important_details_preserved=True,
        issues=[],
        approved=True,
    )

    monkeypatch.setattr(pipeline, "extract_meaning", Mock(return_value=meaning))
    monkeypatch.setattr(pipeline, "classify_chain_request", Mock(return_value=classification))
    monkeypatch.setattr(pipeline, "generate_chain_answer", Mock(return_value=generated))
    monkeypatch.setattr(pipeline, "check_chain_answer", Mock(return_value=checked))

    result = process_chain(Mock(), "I cannot access my account.")

    assert result is not None
    assert result["approved"] is True
    assert result["final_answer"] == generated.final_answer
    assert result["classification"]["category"] == "support"


@pytest.mark.parametrize(
    "failed_stage",
    ["extract_meaning", "classify_chain_request", "generate_chain_answer", "check_chain_answer"],
)
def test_process_chain_stops_when_stage_fails(monkeypatch, meaning, classification, failed_stage):
    from chain import pipeline

    monkeypatch.setattr(pipeline, "extract_meaning", Mock(return_value=meaning))
    monkeypatch.setattr(pipeline, "classify_chain_request", Mock(return_value=classification))
    monkeypatch.setattr(
        pipeline,
        "generate_chain_answer",
        Mock(return_value=GeneratedAnswer(final_answer="A response.")),
    )
    monkeypatch.setattr(
        pipeline,
        "check_chain_answer",
        Mock(return_value=SelfCheckResult(
            is_consistent=True,
            important_details_preserved=True,
            issues=[],
            approved=True,
        )),
    )
    monkeypatch.setattr(pipeline, failed_stage, Mock(return_value=None))

    assert process_chain(Mock(), "I cannot access my account.") is None


@pytest.mark.parametrize("text", ["", "   ", "\n"])
def test_process_chain_rejects_empty_input(text):
    assert process_chain(Mock(), text) is None
