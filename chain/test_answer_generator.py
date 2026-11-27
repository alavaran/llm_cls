
from llm_client import LLMClient

from chain.schemas import StructuredRequest
from chain.answer_generator import generate_chain_answer


def main():
    llm = LLMClient()

    original_text = (
        "I cannot log into my account after changing my password. "
        "I need access urgently because I have an upcoming payment."
    )

    structured_request = StructuredRequest(
        main_idea="The user cannot access their account.",
        user_goal="Restore account access urgently.",
        category="support",
        intent="recover_account_access",
        important_details=[
            "The password was recently changed.",
            "The user has an upcoming payment."
        ],
        constraints=[
            "Access is urgently needed."
        ]
    )

    result = generate_chain_answer(
        llm,
        original_text,
        structured_request,
    )

    if result is None:
        print("Answer generation failed.")
        return

    print("\n========== GENERATED ANSWER ==========")
    print(result.final_answer)


if __name__ == "__main__":
    main()
