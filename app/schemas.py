from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict, field_validator

class Expense(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    transaction_id: str = Field(min_length=1, max_length=80)
    description: str = Field(min_length=3, max_length=500)
    amount: float = Field(gt=0, le=10000000)
    currency: Literal['INR'] = 'INR'
    occurred_at: datetime
    receipt_present: bool = True

    @field_validator('description', 'transaction_id')
    @classmethod
    def strip_nonempty(cls, value):
        if not value.strip():
            raise ValueError('must not be whitespace')
        return value.strip()

class Batch(BaseModel):
    transactions: list[Expense] = Field(min_length=1, max_length=100)

class AgentFinding(BaseModel):
    summary: str = Field(max_length=1500)
    citations: list[str] = Field(max_length=5)
