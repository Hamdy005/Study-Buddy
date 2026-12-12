from pydantic import BaseModel, Field
from typing import Optional

from src.idempotency import IDEMPOTENCY_KEY_MAX_LEN

class QuizRequest(BaseModel):
    difficulty: str = "Medium"
    mcq_count: int = 10
    tf_count: int = 5
    source_type: str = "web"
    material_id: Optional[str] = None
    topic: Optional[str] = None
    idempotency_key: Optional[str] = Field(default=None, max_length=IDEMPOTENCY_KEY_MAX_LEN)


class QuizResponse(BaseModel):
    quiz: dict
    quiz_id: str


class SaveQuizResultRequest(BaseModel):
    quiz_id: str
    result_data: dict
    idempotency_key: Optional[str] = Field(default=None, max_length=IDEMPOTENCY_KEY_MAX_LEN)
