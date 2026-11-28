
from llm_client import LLMClient
from request_pipeline import process_request


def main():
    llm = LLMClient()

    text = "I cannot log into my account."

    result = process_request(llm, text)

    if result is None:
        print("Pipeline failed.")
        return

    print("\n========== REQUEST PIPELINE ==========")
    print(f"Input: {result['input']}")
    print(f"Category: {result['category']}")
    print(f"Intent: {result['intent']}")
    print(f"Response: {result['response']}")
    print("=======================================")


if __name__ == "__main__":
    main()
