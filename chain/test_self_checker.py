
from llm_client import LLMClient

from chain.schemas import StructuredRequest, GeneratedAnswer
from chain.self_checker import check_chain_answer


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

    generated_answer = GeneratedAnswer(
        final_answer=(
            "I understand you're locked out after changing your password "
            "and need access urgently for an upcoming payment. "
            "Please try the password recovery flow and complete "
            "the verification steps. If it does not work, contact "
            "support and explain the urgency. Following these steps "
            "will definitely restore your account."
        )
    )

    result = check_chain_answer(
        llm,
        original_text,
        structured_request,
        generated_answer,
    )

    if result is None:
        print("Self-check failed.")
        return

    print("\n========== SELF-CHECK RESULT ==========")
    print(result.model_dump_json(indent=4))


if __name__ == "__main__":
    main()
