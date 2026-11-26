import json
from pathlib import Path

from llm_client import LLMClient
from prompts import SYSTEM_PROMPTS, build_user_prompt

BASE_DIR = Path(__file__).resolve().parent

EXAMPLES_DIR = BASE_DIR / "examples"
OUTPUT_DIR = BASE_DIR / "outputs" / "experiments"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

llm = LLMClient()

def load_examples() -> dict[str, str]:
    examples = {}

    for file_path in EXAMPLES_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        examples[file_path.stem] = text

    return examples

def run_experiment():
    examples = load_examples()
    results = {}

    for example_name, text in examples.items():
        results[example_name] = {}

        for prompt_name, system_prompt in SYSTEM_PROMPTS.items():
            print(f"Running {prompt_name} on {example_name}...")

            response = llm.generate(
                system_prompt=system_prompt,
                user_prompt=build_user_prompt(text),
            )

            try:
                parsed_response = json.loads(response)
            except (json.JSONDecodeError, TypeError):
                parsed_response = {
                    "error": "Invalid JSON response",
                    "raw_response": response,
                }

            results[example_name][prompt_name] = parsed_response

    return results

def save_results(results: dict):
    output_path = OUTPUT_DIR / "prompt_comparison.json"

    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )

    print(f"Results saved to {output_path}")

if __name__ == "__main__":
    results = run_experiment()
    save_results(results)