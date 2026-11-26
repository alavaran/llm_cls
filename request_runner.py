
import json
from pathlib import Path

from llm_client import LLMClient
from request_pipeline import process_request


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "requests"


def save_result(result: dict, index: int) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"request_{index:02d}.json"

    output_path.write_text(
        json.dumps(result, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Saved: {output_path}")


def main():
    llm = LLMClient()

    test_messages = [
        "I cannot log into my account.",
        "I really like the new design of your application.",
        "I have been waiting for a refund for two weeks. This is unacceptable.",
        "How much does the premium subscription cost?",
        "How does cloud storage work?",
    ]

    for index, text in enumerate(test_messages, start=1):
        print("\n" + "=" * 60)
        print(f"USER: {text}")

        result = process_request(llm, text)

        if result is None:
            print("Processing failed.")
            continue

        print(f"CATEGORY: {result['category']}")
        print(f"INTENT: {result['intent']}")
        print(f"ASSISTANT: {result['response']}")

        save_result(result, index)


if __name__ == "__main__":
    main()
