from __future__ import annotations

import argparse
import json
from pathlib import Path

from reco_ranker.pipeline import RecommenderSystem



def main():
    parser = argparse.ArgumentParser(description="baseline comparison benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path("data/sample_movielens"))
    parser.add_argument("--candidate-pool-size", type=int, default=100)
    parser.add_argument("--negative-samples", type=int, default=24)
    parser.add_argument("--ranking-top-k", type=int, default=5)
    parser.add_argument("--positive-threshold", type=float, default=4.0)
    parser.add_argument("--dislike-threshold", type=float, default=3.0)
    parser.add_argument("--min-user-positive", type=int, default=6)
    parser.add_argument("--recent-window", type=int, default=5)
    parser.add_argument("--hard-negative-ratio", type=float, default=0.6)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    system = RecommenderSystem.fit_from_dir(
        data_dir=args.data_dir,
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

    print(json.dumps(system.baseline_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
