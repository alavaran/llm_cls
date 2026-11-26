
from llm_client import LLMClient
from classifier import classify_request


def main():
    llm = LLMClient()

    test_messages = [
        "I cannot log into my account.",
        "I really like the new design of your application.",
        "I have been waiting for a refund for two weeks. This is unacceptable.",
        "How much does the premium subscription cost?",
        "How does cloud storage work?",
    ]

    for message in test_messages:
        print(f"\nMessage: {message}")

        result = classify_request(llm, message)

        if result:
            print(f"Category: {result.category}")
            print(f"Intent: {result.intent}")


if __name__ == "__main__":
    main()
