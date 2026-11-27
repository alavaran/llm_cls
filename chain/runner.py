
import json
import logging

from pathlib import Path

from llm_client import LLMClient
from chain.pipeline import process_chain


ROOT_DIR = Path(__file__).resolve().parent.parent

EXAMPLES_DIR = ROOT_DIR / "examples" / "chain"
OUTPUT_DIR = ROOT_DIR / "outputs" / "chain"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    example_files = sorted(EXAMPLES_DIR.glob("*.txt"))

    if not example_files:
        logger.error("No example files found.")
        return

    llm = LLMClient()

    total = 0
    approved = 0
    rejected = 0
    failed = 0

    for example_file in example_files:
        total += 1

        logger.info("=" * 60)
        logger.info("Processing: %s", example_file.name)

        text = example_file.read_text(encoding="utf-8").strip()

        if not text:
            logger.warning("Empty example: %s", example_file.name)
            failed += 1
            continue

        try:
            result = process_chain(llm, text)

            if result is None:
                failed += 1
                logger.error("Pipeline failed: %s", example_file.name)
                continue

            output_file = OUTPUT_DIR / f"{example_file.stem}.json"

            with output_file.open("w", encoding="utf-8") as file:
                json.dump(
                    result,
                    file,
                    indent=4,
                    ensure_ascii=False,
                )

            if result["approved"]:
                approved += 1
                logger.info("Result approved.")
            else:
                rejected += 1
                logger.warning("Result rejected.")

            logger.info("Saved: %s", output_file)

        except Exception:
            failed += 1
            logger.exception(
                "Unexpected error processing %s",
                example_file.name,
            )

    print("\n" + "=" * 60)
    print("BATCH PROCESSING SUMMARY")
    print("=" * 60)

    print(f"Total examples: {total}")
    print(f"Approved: {approved}")
    print(f"Rejected: {rejected}")
    print(f"Failed: {failed}")

    if total:
        print(f"Approval rate: {approved / total * 100:.1f}%")

    print("=" * 60)


if __name__ == "__main__":
    main()
