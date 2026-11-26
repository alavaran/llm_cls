from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

class TextAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1)

    category: Literal[
        "technology",
        "healthcare",
        "business",
        "economics",
        "other",
    ]

    sentiment: Literal[
        "positive",
        "negative",
        "neutral",
        "mixed",
    ]

    key_points: list[str] = Field(min_length=3, max_length=3)

    final_answer: str = Field(min_length=1)

class RequestClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal[
        "support",
        "feedback",
        "complaint",
        "sales",
        "general_question",
    ]

    intent: str = Field(min_length=1)
