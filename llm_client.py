import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


class LLMClient:
    def __init__(self):
        api_key = os.getenv("DEEPSEEK_API_KEY")
        base_url = os.getenv("DEEPSEEK_BASE_URL")
        self.model = os.getenv("DEEPSEEK_MODEL")

        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY is not set")

        if not self.model:
            raise ValueError("DEEPSEEK_MODEL is not set")

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=60.0,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            extra_body={
                "thinking": {"type": "disabled"}
            },
        )

        return response.choices[0].message.content
