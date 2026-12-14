from typing import Any
from pydantic import BaseModel, Field, ConfigDict

class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str
    args: dict[str, Any] = Field(default_factory=dict)

class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    command: str
    steps: list[Step] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
