
from llm_client import LLMClient

from chain.schemas import MeaningExtraction
from chain.chain_classifier import classify_chain_request


def main():
    llm = LLMClient()

    meaning = MeaningExtraction(
        main_idea="The user cannot access their account.",
        user_goal="Restore account access urgently.",
        important_details=[
            "The password was recently changed.",
            "The user has an upcoming payment."
        ],
        constraints=[
            "Access is urgently needed."
        ]
    )

    result = classify_chain_request(llm, meaning)

    if result is None:
        print("Classification failed.")
        return

    print("\n========== CLASSIFICATION ==========")
    print(result.model_dump_json(indent=4))


if __name__ == "__main__":
    main()
