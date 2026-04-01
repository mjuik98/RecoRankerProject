from __future__ import annotations

import argparse
import json
from pathlib import Path

from reco_ranker.pipeline import train_and_save



def main():
    parser = argparse.ArgumentParser(description="추천/랭킹 시스템 학습 스크립트")
    parser.add_argument("--data-dir", type=Path, default=Path("data/sample_movielens"))
    parser.add_argument("--artifact-path", type=Path, default=Path("artifacts/recommender.joblib"))
    parser.add_argument("--candidate-pool-size", type=int, default=100)
    parser.add_argument("--negative-samples", type=int, default=30)
    parser.add_argument("--ranking-top-k", type=int, default=10)
    parser.add_argument("--positive-threshold", type=float, default=4.0)
    parser.add_argument("--dislike-threshold", type=float, default=3.0)
    parser.add_argument("--min-user-positive", type=int, default=6)
    parser.add_argument("--recent-window", type=int, default=5)
    parser.add_argument("--hard-negative-ratio", type=float, default=0.6)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    system = train_and_save(
        data_dir=args.data_dir,
        artifact_path=args.artifact_path,
        candidate_pool_size=args.candidate_pool_size,
        negative_samples=args.negative_samples,
        ranking_top_k=args.ranking_top_k,
        positive_threshold=args.positive_threshold,
        dislike_threshold=args.dislike_threshold,
        min_user_positive=args.min_user_positive,
        recent_window=args.recent_window,
        hard_negative_ratio=args.hard_negative_ratio,
        random_state=args.random_state,
    )

    print("학습 완료")
    print(f"artifact: {args.artifact_path}")
    print(
        json.dumps(
            {
                "datasetSummary": system.dataset_summary,
                "config": system.config,
                "metrics": system.metrics,
                "baselineMetrics": system.baseline_metrics,
                "trainHistory": system.train_history,
                "artifactMetadata": system.artifact_metadata,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
