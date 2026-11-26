from pydantic import ValidationError

from schemas import TextAnalysis


data = {
    "summary": "The company introduced a remote work policy.",
    "category": "finance",
    "sentiment": "positive",
    "key_points": [
        "Employees can work remotely three days per week.",
        "The policy aims to improve productivity.",
        "Weekly team meetings will continue.",
    ],
    "final_answer": "The company is introducing flexible working conditions.",
}

try:
    result = TextAnalysis.model_validate(data)
    print(result)
    print(result.summary)
    print(result.category)

except ValidationError as e:
    print(e)