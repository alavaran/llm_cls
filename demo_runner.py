
import json
import logging
from pathlib import Path
from datetime import datetime

from llm_client import LLMClient
from chain.pipeline import process_chain


BASE_DIR = Path(__file__).resolve().parent
DEMO_DIR = BASE_DIR / "examples" / "chain"
OUTPUT_DIR = BASE_DIR / "outputs" / "demo"

logger = logging.getLogger(__name__)


def run_demo() -> None:
    examples = sorted(DEMO_DIR.glob("*.txt"))

    if not examples:
        print("No demo examples found.")
        return

    llm = LLMClient()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    successful = 0
    failed = 0

    print("\n========== DEMO MODE ==========")

    for example_path in examples:
        print(f"\nProcessing: {example_path.name}")

        text = example_path.read_text(encoding="utf-8")

        result = process_chain(llm, text)

        if result is None:
            failed += 1
            print("Processing failed.")
            continue

        successful += 1

        print(f"Category: {result['classification']['category']}")
        print(f"Intent: {result['classification']['intent']}")
        print(f"Approved: {result['approved']}")
        print(f"Answer: {result['final_answer']}")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        output_path = OUTPUT_DIR / (
            f"{example_path.stem}_{timestamp}.json"
        )

        output_path.write_text(
            json.dumps(result, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )

        print(f"Saved: {output_path}")

    print("\n========== DEMO SUMMARY ==========")
    print(f"Total: {len(examples)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print("==================================")


if __name__ == "__main__":
    run_demo()
