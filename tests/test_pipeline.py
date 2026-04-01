from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reco_ranker.data import load_movielens, temporal_holdout_split  # noqa: E402
from reco_ranker.pipeline import ARTIFACT_SCHEMA_VERSION, RecommenderSystem  # noqa: E402


@lru_cache(maxsize=1)
def trained_system() -> RecommenderSystem:
    data_dir = ROOT / "data" / "sample_movielens"
    return RecommenderSystem.fit_from_dir(
        data_dir=data_dir,
        candidate_pool_size=60,
        negative_samples=16,
        ranking_top_k=5,
        min_user_positive=6,
        dislike_threshold=3.0,
        recent_window=5,
    )



def test_temporal_split_is_leakage_safe():
    data_dir = ROOT / "data" / "sample_movielens"
    bundle = load_movielens(data_dir)
    split = temporal_holdout_split(bundle.ratings, positive_threshold=4.0, min_user_positive=6)

    train_keys = set(zip(split.train_all["userId"], split.train_all["movieId"], split.train_all["timestamp"]))
    val_keys = set(zip(split.val_positive["userId"], split.val_positive["movieId"], split.val_positive["timestamp"]))
    test_keys = set(zip(split.test_positive["userId"], split.test_positive["movieId"], split.test_positive["timestamp"]))
    eval_keys = set(zip(split.eval_all["userId"], split.eval_all["movieId"], split.eval_all["timestamp"]))

    assert train_keys.isdisjoint(val_keys)
    assert train_keys.isdisjoint(test_keys)
    assert val_keys.isdisjoint(test_keys)
    assert test_keys.isdisjoint(eval_keys)
    assert val_keys.issubset(eval_keys)
    assert len(split.eval_users) > 0



def test_training_and_recommendation_outputs_baselines_and_metadata():
    system = trained_system()
    result = system.recommend_for_user(user_id=1, top_k=5)

    assert result["userId"] == 1
    assert len(result["items"]) == 5
    assert "candidate_coverage" in system.metrics
    assert "baselineMetrics" not in result
    assert system.metrics["num_eval_users"] > 0
    assert system.artifact_metadata["schemaVersion"] == ARTIFACT_SCHEMA_VERSION
    assert "reranker" in system.baseline_metrics
    assert "hybrid_candidate" in system.baseline_metrics



def test_seen_and_disliked_items_are_filtered_from_candidates():
    system = trained_system()
    user_id = 1
    state = system.candidate_generator.get_user_state(user_id)
    candidates = system.candidate_generator.generate(user_id, top_k=80)
    candidate_ids = {candidate.movie_id for candidate in candidates}

    assert candidate_ids.isdisjoint(state.seen_items)
    assert candidate_ids.isdisjoint(state.disliked_items)



def test_seed_recommendation_is_stateless():
    system = trained_system()
    before_feature_users = set(system.feature_store.user_profiles.keys())
    before_candidate_users = set(system.candidate_generator.user_positive_items.keys())

    result = system.recommend_for_seed_items(seed_movie_ids=[1, 2, 3], top_k=5)

    after_feature_users = set(system.feature_store.user_profiles.keys())
    after_candidate_users = set(system.candidate_generator.user_positive_items.keys())

    assert result["seedMovieIds"] == [1, 2, 3]
    assert len(result["items"]) == 5
    assert before_feature_users == after_feature_users
    assert before_candidate_users == after_candidate_users



def test_explanation_contains_feature_contributions():
    system = trained_system()
    recommendation = system.recommend_for_user(user_id=1, top_k=1)
    movie_id = recommendation["items"][0]["movieId"]
    explanation = system.explain_for_user(user_id=1, movie_id=movie_id)

    assert explanation["movie"]["movieId"] == movie_id
    assert explanation["topPositiveFeatures"]
    assert "featureValues" in explanation
