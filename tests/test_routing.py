
from collections import defaultdict

from llm_client import LLMClient
from classifier import classify_request
from response_generator import generate_response


def main():
    llm = LLMClient()

    test_cases = [
        # Support
        ("I cannot log into my account.", "support"),
        ("The application crashes every time I open it.", "support"),

        # Feedback
        ("I really like the new design of your application.", "feedback"),
        ("It would be great to add a dark mode.", "feedback"),

        # Complaint
        ("I have been waiting for a refund for two weeks. This is unacceptable.", "complaint"),
        ("Your service has become extremely slow. I am disappointed.", "complaint"),

        # Sales
        ("How much does the premium subscription cost?", "sales"),
        ("Can I purchase an annual subscription?", "sales"),

        # General question
        ("How does cloud storage work?", "general_question"),
        ("What is the difference between RAM and storage?", "general_question"),
    ]

    total = 0
    correct = 0
    failed = 0

    category_stats = defaultdict(lambda: {"total": 0, "correct": 0})

    for text, expected_category in test_cases:
        total += 1
        category_stats[expected_category]["total"] += 1

        print("\n" + "=" * 60)
        print(f"USER: {text}")
        print(f"EXPECTED: {expected_category}")

        classification = classify_request(llm, text)

        if classification is None:
            failed += 1
            print("CLASSIFICATION FAILED")
            continue

        actual_category = classification.category

        print(f"ACTUAL: {actual_category}")
        print(f"INTENT: {classification.intent}")

        if actual_category == expected_category:
            correct += 1
            category_stats[expected_category]["correct"] += 1
            print("RESULT: PASS")
        else:
            print("RESULT: FAIL")

        response = generate_response(
            llm=llm,
            text=text,
            classification=classification,
        )

        print(f"\nASSISTANT: {response}")

    accuracy = correct / total * 100 if total else 0

    print("\n" + "=" * 60)
    print("CLASSIFICATION STATISTICS")
    print("=" * 60)

    print(f"Total: {total}")
    print(f"Correct: {correct}")
    print(f"Failed: {failed}")
    print(f"Incorrect: {total - correct - failed}")
    print(f"Accuracy: {accuracy:.2f}%")

    print("\nAccuracy by category:")

    for category, stats in category_stats.items():
        category_accuracy = (
            stats["correct"] / stats["total"] * 100
            if stats["total"] else 0
        )

        print(
            f"{category}: "
            f"{stats['correct']}/{stats['total']} "
            f"({category_accuracy:.2f}%)"
        )

    print("=" * 60)


if __name__ == "__main__":
    main()
