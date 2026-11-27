import json
import logging

from llm_client import LLMClient
from chain.pipeline import process_chain


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def main():
    llm = LLMClient()

    user_message = (
        "I cannot log into my account after changing my password. "
        "I need access urgently because I have an upcoming payment."
    )

    result = process_chain(
        llm=llm,
        text=user_message,
    )

    print("\n" + "=" * 60)
    print("PIPELINE RESULT")
    print("=" * 60)

    if result is None:
        print("Pipeline failed.")
        return

    print(json.dumps(result, indent=4, ensure_ascii=False))

    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)

    print(result["final_answer"])

    print("\n" + "=" * 60)
    print(f"SELF-CHECK APPROVED: {result['approved']}")
    print("=" * 60)


if __name__ == "__main__":
    main()