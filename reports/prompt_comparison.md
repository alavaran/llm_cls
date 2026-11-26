# Prompt Engineering Experiment

## Objective

Compare three system prompt variants (A, B, C) using identical input texts and evaluate output quality and consistency.

## Test Dataset

- example_1: Remote work policy
- example_2: AI in healthcare
- example_3: Central bank interest rate decision

Total API requests: 9.

## Evaluation Results

| Criterion | Prompt A | Prompt B | Prompt C |
|---|---|---|---|
| Valid JSON | Pass | Pass | Pass |
| Consistent JSON schema | Pass | Fail | Pass |
| Exactly 3 key points | Pass | Fail | Pass |
| Concise summary | Partial | Pass | Pass |
| Helpful response | Pass | Missing | Pass |

## Observations

### Prompt A
- Produces detailed and informative responses.
- Maintains the expected JSON structure.
- Summaries and helpful responses can be unnecessarily verbose.

### Prompt B
- Extracts the main idea and important details.
- Does not maintain a consistent JSON schema.
- Does not provide the required helpful_response field.

### Prompt C
- Produces consistent structured JSON.
- Follows the requested key point count.
- Generates concise summaries and helpful responses.
- May omit some secondary but relevant details.

## Conclusion

Prompt C was selected as the best baseline for the LLM pipeline.

Its explicit instructions and output constraints make the results more predictable and easier to process programmatically.

However, prompt instructions alone cannot guarantee output correctness. Additional programmatic validation is required.

## Limitations

- Only three input texts were tested.
- Model outputs can vary between API calls.
- Multiple prompt characteristics were changed simultaneously, so this is a practical comparison rather than a controlled experiment.