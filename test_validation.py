
import json

from pydantic import ValidationError

from schemas import TextAnalysis


valid_data = {
    "summary": "Test summary",
    "category": "technology",
    "sentiment": "neutral",
    "key_points": [
        "First point",
        "Second point",
        "Third point",
    ],
    "final_answer": "Test answer",
}


def test_invalid_json():
    raw_response = '{"summary": "Test",}'
    
    try:
        json.loads(raw_response)
    except json.JSONDecodeError:
        print("PASS: Invalid JSON detected")


def test_missing_field():
    data = valid_data.copy()
    del data["category"]

    try:
        TextAnalysis.model_validate(data)
    except ValidationError:
        print("PASS: Missing field detected")


def test_wrong_type():
    data = valid_data.copy()
    data["key_points"] = "Not a list"

    try:
        TextAnalysis.model_validate(data)
    except ValidationError:
        print("PASS: Wrong type detected")


if __name__ == "__main__":
    test_invalid_json()
    test_missing_field()
    test_wrong_type()
