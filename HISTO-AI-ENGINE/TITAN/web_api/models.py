from pydantic import BaseModel
from typing import Any, Dict, List, Optional


class JobStatus(BaseModel):
    job_id: str
    status: str          # queued | patching | extracting_features | aggregating | done | error
    progress: int        # 0-100
    error: Optional[str] = None
    completed_at: Optional[str] = None


class AnalysisResult(BaseModel):
    slide: str
    predicted_class: int
    probabilities: List[float]
    model: str
    metadata: Optional[Dict[str, Any]] = None
