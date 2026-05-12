from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    # Backward-compatible single protein field.
    protein_sequence: str | None = None
    # New multi-protein field. Either this OR protein_sequence must be non-empty.
    protein_sequences: list[str] | None = None
    rna_sequence: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PredictionResponse(BaseModel):
    status: str
    affinity_score: float
    predicted_rna_class: str
    model_scope: str
    used_features: list[str]
    structure_source: str
    job_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
