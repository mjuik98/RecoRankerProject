from __future__ import annotations

from pathlib import Path

import joblib

from .pipeline import ARTIFACT_SCHEMA_VERSION, RecommenderSystem



def load_recommender(artifact_path: str | Path) -> RecommenderSystem:
    artifact_path = Path(artifact_path)
    if not artifact_path.exists():
        raise FileNotFoundError(f"아티팩트를 찾을 수 없습니다: {artifact_path}")
    model = joblib.load(artifact_path)
    if not isinstance(model, RecommenderSystem):
        raise TypeError("joblib 파일이 RecommenderSystem 타입이 아닙니다.")

    schema_version = str(model.artifact_metadata.get("schemaVersion", ""))
    if schema_version != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            f"artifact schema version mismatch: expected={ARTIFACT_SCHEMA_VERSION}, got={schema_version}"
        )
    return model
