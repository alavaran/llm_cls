
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from llm_client import LLMClient
from prompts import STRUCTURED_SYSTEM_PROMPT, build_user_prompt
from schemas import TextAnalysis
from request_pipeline import process_request


BASE_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = BASE_DIR / "examples"
OUTPUT_DIR = BASE_DIR / "outputs"
REQUEST_OUTPUT_DIR = OUTPUT_DIR / "requests"


# =========================
# DAY 3: TEXT ANALYSIS
# =========================

def process_text(
    llm: LLMClient,
    text: str,
    max_retries: int = 2,
) -> TextAnalysis | None:

    user_prompt = build_user_prompt(text)

    for attempt in range(max_retries + 1):
        response = llm.generate(
            system_prompt=STRUCTURED_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        if not response or not response.strip():
            print("Error: LLM returned an empty response.")
            continue

        try:
            data = json.loads(response)
            result = TextAnalysis.model_validate(data)
            return result

        except json.JSONDecodeError as e:
            print(f"Invalid JSON (attempt {attempt + 1}): {e}")

        except ValidationError as e:
            print(f"Schema validation failed (attempt {attempt + 1}):\n{e}")

        if attempt < max_retries:
            print("Retrying LLM request...")

    print("Error: Maximum retry attempts reached.")
    return None


def load_examples() -> list[Path]:
    return sorted(EXAMPLES_DIR.glob("*.txt"))


def save_result(result: TextAnalysis, filename: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"{filename}_result.json"

    output_path.write_text(
        result.model_dump_json(indent=4),
        encoding="utf-8",
    )

    print(f"Saved: {output_path}")


def run_day3(llm: LLMClient) -> None:
    examples = load_examples()

    if not examples:
        print("No example files found.")
        return

    category_counts = Counter()
    sentiment_counts = Counter()

    for example_path in examples:
        text = example_path.read_text(encoding="utf-8")

        print(f"\nProcessing: {example_path.name}")

        result = process_text(llm, text)

        if result is None:
            print(f"Skipping {example_path.name}.")
            continue

        category_counts[result.category] += 1
        sentiment_counts[result.sentiment] += 1

        print("\n========== RESULT ==========")
        print(result.model_dump_json(indent=4))
        print("============================")

        save_result(result, example_path.stem)

    print("\n========== PIPELINE STATISTICS ==========")

    print("\nCategories:")
    for category, count in category_counts.most_common():
        print(f"{category}: {count}")

    print("\nSentiments:")
    for sentiment, count in sentiment_counts.most_common():
        print(f"{sentiment}: {count}")

    print(f"\nSuccessfully processed: {sum(category_counts.values())}")
    print("=========================================")


# =========================
# DAY 4: CLASSIFICATION & ROUTING
# =========================

def save_request_result(result: dict) -> None:
    REQUEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = REQUEST_OUTPUT_DIR / f"request_{timestamp}.json"

    output_path.write_text(
        json.dumps(result, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nSaved: {output_path}")


def run_day4(llm: LLMClient) -> None:
    text = input("\nEnter your message: ").strip()

    if not text:
        print("Error: Message cannot be empty.")
        return

    print("\nProcessing request...")

    result = process_request(llm, text)

    if result is None:
        print("Request processing failed.")
        return

    print("\n========== REQUEST RESULT ==========")
    print(f"USER: {result['input']}")
    print(f"CATEGORY: {result['category']}")
    print(f"INTENT: {result['intent']}")
    print(f"\nASSISTANT: {result['response']}")
    print("====================================")

    save_request_result(result)


# =========================
# MAIN MENU
# =========================

def main():
    llm = LLMClient()

    while True:
        print("\n" + "=" * 45)
        print("LLM PROCESSING PIPELINE")
        print("=" * 45)
        print("1. Text analysis (Day 3)")
        print("2. Request classification & routing (Day 4)")
        print("0. Exit")

        choice = input("\nSelect an option: ").strip()

        if choice == "1":
            run_day3(llm)

        elif choice == "2":
            run_day4(llm)

        elif choice == "0":
            print("Exiting pipeline.")
            break

        else:
            print("Invalid option. Please try again.")


if __name__ == "__main__":
    main()
