from pydantic import BaseModel, Field
from typing import Optional

from src.idempotency import IDEMPOTENCY_KEY_MAX_LEN

class SummarizeRequest(BaseModel):
    material_id: str
    idempotency_key: Optional[str] = Field(default=None, max_length=IDEMPOTENCY_KEY_MAX_LEN)


class SummarizeResponse(BaseModel):
    summary: str
    time_taken: float
