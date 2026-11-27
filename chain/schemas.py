
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class MeaningExtraction(BaseModel):
    """Extracted meaning and important details from the input."""

    model_config = ConfigDict(extra="forbid")

    main_idea: str = Field(min_length=1)
    user_goal: str = Field(min_length=1)
    important_details: list[str] = Field(min_length=1)
    constraints: list[str]


class ChainClassification(BaseModel):
    """Classification of the user's request."""

    model_config = ConfigDict(extra="forbid")

    category: Literal[
        "support",
        "feedback",
        "complaint",
        "sales",
        "general_question",
    ]
    intent: str = Field(min_length=1)


class StructuredRequest(BaseModel):
    """Combined structured representation of the request."""

    model_config = ConfigDict(extra="forbid")

    main_idea: str = Field(min_length=1)
    user_goal: str = Field(min_length=1)
    category: Literal[
        "support",
        "feedback",
        "complaint",
        "sales",
        "general_question",
    ]
    intent: str = Field(min_length=1)
    important_details: list[str] = Field(min_length=1)
    constraints: list[str]


class GeneratedAnswer(BaseModel):
    """Generated response."""

    model_config = ConfigDict(extra="forbid")

    final_answer: str = Field(min_length=1)


class SelfCheckResult(BaseModel):
    """Result of the final answer quality check."""

    model_config = ConfigDict(extra="forbid")

    is_consistent: bool
    important_details_preserved: bool
    issues: list[str]
    approved: bool
