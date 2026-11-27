
from chain.schemas import MeaningExtraction, ChainClassification
from chain.structured_builder import build_structured_request


def main():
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

    classification = ChainClassification(
        category="support",
        intent="recover_account_access"
    )

    result = build_structured_request(
        meaning,
        classification,
    )

    print("\n========== STRUCTURED REQUEST ==========")
    print(result.model_dump_json(indent=4))

    assert result.category == "support"
    assert result.intent == "recover_account_access"
    assert len(result.important_details) == 2

    print("\nStructured request test passed!")


if __name__ == "__main__":
    main()
