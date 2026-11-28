import json
from chain.meaning_extractor import extract_meaning
from chain.chain_classifier import classify_chain_request
from chain.answer_generator import generate_chain_answer
from chain.self_checker import check_chain_answer
from chain.schemas import MeaningExtraction, StructuredRequest, GeneratedAnswer


def test_meaning_extractor_parses_response(llm_mock, valid_meaning_data):
    llm_mock.generate.return_value = json.dumps(valid_meaning_data)

    result = extract_meaning(llm_mock, "I cannot access my account.", max_retries=0)

    assert result is not None
    assert result.main_idea == valid_meaning_data["main_idea"]


def test_meaning_extractor_retries_invalid_json(llm_mock, valid_meaning_data):
    llm_mock.generate.side_effect = ["not JSON", json.dumps(valid_meaning_data)]

    result = extract_meaning(llm_mock, "I cannot access my account.", max_retries=1)

    assert result is not None
    assert llm_mock.generate.call_count == 2


def test_chain_classifier_parses_response(llm_mock, valid_meaning_data):
    meaning = MeaningExtraction.model_validate(valid_meaning_data)
    llm_mock.generate.return_value = json.dumps(
        {"category": "support", "intent": "recover_account_access"}
    )

    result = classify_chain_request(llm_mock, meaning, max_retries=0)

    assert result is not None
    assert result.category == "support"


def test_answer_generator_parses_response(llm_mock, valid_structured_request_data):
    request = StructuredRequest.model_validate(valid_structured_request_data)
    llm_mock.generate.return_value = json.dumps(
        {"final_answer": "Please use password recovery."}
    )

    result = generate_chain_answer(
        llm_mock,
        "I cannot access my account.",
        request,
        max_retries=0,
    )

    assert result is not None
    assert result.final_answer == "Please use password recovery."


def test_answer_generator_includes_self_check_feedback(llm_mock, valid_structured_request_data):
    request = StructuredRequest.model_validate(valid_structured_request_data)
    llm_mock.generate.return_value = json.dumps({"final_answer": "Updated answer."})

    result = generate_chain_answer(
        llm_mock,
        "I cannot access my account.",
        request,
        feedback=["Do not promise guaranteed account recovery."],
        max_retries=0,
    )

    assert result is not None
    assert "Do not promise guaranteed account recovery." in llm_mock.generate.call_args.args[1]


def test_self_checker_parses_response(llm_mock, valid_structured_request_data):
    request = StructuredRequest.model_validate(valid_structured_request_data)
    answer = GeneratedAnswer(final_answer="Please use password recovery.")
    llm_mock.generate.return_value = json.dumps({
        "is_consistent": True,
        "important_details_preserved": True,
        "issues": [],
        "approved": True,
    })

    result = check_chain_answer(
        llm_mock,
        "I cannot access my account.",
        request,
        answer,
        max_retries=0,
    )

    assert result is not None
    assert result.approved is True
