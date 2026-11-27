
from chain.meaning_extractor import extract_meaning
from llm_client import LLMClient


def main():
    llm = LLMClient()

    text = (
        "I cannot log into my account after changing my password. "
        "I need access urgently because I have an upcoming payment."
    )

    result = extract_meaning(llm, text)

    if result is None:
        print("Meaning extraction failed.")
        return

    print("\n========== EXTRACTED MEANING ==========")
    print(result.model_dump_json(indent=4))


if __name__ == "__main__":
    main()
