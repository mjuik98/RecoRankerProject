from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import platform
import random
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .candidate import Candidate, CandidateUserState, HybridCandidateGenerator
from .data import DatasetBundle, load_movielens, summarize_dataset, temporal_holdout_split
from .features import FeatureRow, FeatureStore, UserFeatureContext
from .metrics import candidate_coverage, catalog_coverage, evaluate_ranking


ARTIFACT_SCHEMA_VERSION = "2.0.0"
PACKAGE_VERSION = "2.0.0"


@dataclass(slots=True)
class RecommenderSystem:
    feature_store: FeatureStore
    candidate_generator: HybridCandidateGenerator
    ranker: Any
    metrics: dict[str, float]
    baseline_metrics: dict[str, dict[str, float]]
    config: dict[str, Any]
    dataset_summary: dict[str, int | float]
    train_history: dict[str, Any] = field(default_factory=dict)
    artifact_metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def fit_from_dir(
        cls,
        data_dir: str | Path,
        *,
        random_state: int = 42,
        positive_threshold: float = 4.0,
        dislike_threshold: float = 3.0,
        min_user_positive: int = 6,
        candidate_pool_size: int = 100,
        negative_samples: int = 30,
        ranking_top_k: int = 10,
        recent_window: int = 5,
        hard_negative_ratio: float = 0.6,
    ) -> "RecommenderSystem":
        bundle = load_movielens(data_dir)
        return cls.fit(
            bundle=bundle,
            random_state=random_state,
            positive_threshold=positive_threshold,
            dislike_threshold=dislike_threshold,
            min_user_positive=min_user_positive,
            candidate_pool_size=candidate_pool_size,
            negative_samples=negative_samples,
            ranking_top_k=ranking_top_k,
            recent_window=recent_window,
            hard_negative_ratio=hard_negative_ratio,
        )

    @classmethod
    def fit(
        cls,
        bundle: DatasetBundle,
        *,
        random_state: int = 42,
        positive_threshold: float = 4.0,
        dislike_threshold: float = 3.0,
        min_user_positive: int = 6,
        candidate_pool_size: int = 100,
        negative_samples: int = 30,
        ranking_top_k: int = 10,
        recent_window: int = 5,
        hard_negative_ratio: float = 0.6,
    ) -> "RecommenderSystem":
        random.seed(random_state)
        np.random.seed(random_state)

        split = temporal_holdout_split(
            bundle.ratings,
            positive_threshold=positive_threshold,
            min_user_positive=min_user_positive,
        )

        if split.val_positive.empty or split.test_positive.empty:
            raise RuntimeError(
                "3-way temporal split 에 필요한 validation/test positive 샘플이 충분하지 않습니다."
            )

        feature_store_train = FeatureStore(
            recent_window=recent_window,
            dislike_threshold=dislike_threshold,
        ).fit(
            bundle.movies,
            train_all=split.train_all,
            train_positive=split.train_positive,
        )

        candidate_generator_train = HybridCandidateGenerator(
            dislike_threshold=dislike_threshold,
        ).fit(
            train_all=split.train_all,
            train_positive=split.train_positive,
            user_content_profiles=feature_store_train.user_profiles,
            item_content_matrix=feature_store_train.item_genre_matrix,
            item_ids=feature_store_train.item_ids,
        )

        training_rows, training_labels, training_summary = cls._build_training_examples(
            val_positive=split.val_positive,
            feature_store=feature_store_train,
            candidate_generator=candidate_generator_train,
            candidate_pool_size=candidate_pool_size,
            negative_samples=negative_samples,
            hard_negative_ratio=hard_negative_ratio,
            random_state=random_state,
        )

        if not training_rows or len(set(training_labels)) < 2:
            raise RuntimeError("랭킹 모델 학습에 필요한 양/음성 샘플이 충분하지 않습니다.")

        X_train = feature_store_train.feature_matrix(training_rows)
        y_train = np.array(training_labels, dtype=int)

        ranker = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=600,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )
        ranker.fit(X_train, y_train)

        feature_store = FeatureStore(
            recent_window=recent_window,
            dislike_threshold=dislike_threshold,
        ).fit(
            bundle.movies,
            train_all=split.eval_all,
            train_positive=split.eval_positive,
        )

        candidate_generator = HybridCandidateGenerator(
            dislike_threshold=dislike_threshold,
        ).fit(
            train_all=split.eval_all,
            train_positive=split.eval_positive,
            user_content_profiles=feature_store.user_profiles,
            item_content_matrix=feature_store.item_genre_matrix,
            item_ids=feature_store.item_ids,
        )

        ground_truth = {
            int(row["userId"]): int(row["movieId"])
            for _, row in split.test_positive.iterrows()
        }

        predictions_reranker: dict[int, list[int]] = {}
        predictions_popularity: dict[int, list[int]] = {}
        predictions_content: dict[int, list[int]] = {}
        predictions_cf: dict[int, list[int]] = {}
        predictions_hybrid: dict[int, list[int]] = {}
        candidate_ids_by_user: dict[int, list[int]] = {}

        for user_id in split.eval_users:
            user_id = int(user_id)
            state = candidate_generator.get_user_state(user_id)
            context = feature_store.build_user_context(user_id)

            popularity_items = candidate_generator.generate_from_state(state, top_k=ranking_top_k, mode="popularity")
            content_items = candidate_generator.generate_from_state(state, top_k=ranking_top_k, mode="content")
            cf_items = candidate_generator.generate_from_state(state, top_k=ranking_top_k, mode="cf")
            hybrid_candidates = candidate_generator.generate_from_state(state, top_k=candidate_pool_size, mode="hybrid")

            reranked = cls._rerank_candidates_from_state(
                state=state,
                context=context,
                feature_store=feature_store,
                candidate_generator=candidate_generator,
                ranker=ranker,
                candidate_pool_size=candidate_pool_size,
                top_k=ranking_top_k,
            )

            candidate_ids_by_user[user_id] = [candidate.movie_id for candidate in hybrid_candidates]
            predictions_popularity[user_id] = [candidate.movie_id for candidate in popularity_items[:ranking_top_k]]
            predictions_content[user_id] = [candidate.movie_id for candidate in content_items[:ranking_top_k]]
            predictions_cf[user_id] = [candidate.movie_id for candidate in cf_items[:ranking_top_k]]
            predictions_hybrid[user_id] = [candidate.movie_id for candidate in hybrid_candidates[:ranking_top_k]]
            predictions_reranker[user_id] = [item["movieId"] for item in reranked]

        metrics = evaluate_ranking(predictions_reranker, ground_truth, k=ranking_top_k)
        metrics["candidate_coverage"] = candidate_coverage(candidate_ids_by_user, ground_truth)
        metrics[f"catalog_coverage@{ranking_top_k}"] = catalog_coverage(
            predictions_reranker,
            catalog_size=len(feature_store.item_ids),
            k=ranking_top_k,
        )

        baseline_metrics = {
            "popularity": cls._baseline_metric_block(predictions_popularity, ground_truth, ranking_top_k, len(feature_store.item_ids)),
            "content_only": cls._baseline_metric_block(predictions_content, ground_truth, ranking_top_k, len(feature_store.item_ids)),
            "cf_only": cls._baseline_metric_block(predictions_cf, ground_truth, ranking_top_k, len(feature_store.item_ids)),
            "hybrid_candidate": cls._baseline_metric_block(predictions_hybrid, ground_truth, ranking_top_k, len(feature_store.item_ids)),
            "reranker": dict(metrics),
        }

        config = {
            "random_state": random_state,
            "positive_threshold": positive_threshold,
            "dislike_threshold": dislike_threshold,
            "min_user_positive": min_user_positive,
            "candidate_pool_size": candidate_pool_size,
            "negative_samples": negative_samples,
            "ranking_top_k": ranking_top_k,
            "recent_window": recent_window,
            "hard_negative_ratio": hard_negative_ratio,
            "ranker": "standardized_logistic_regression",
            "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        }

        train_history = {
            **training_summary,
            "split_summary": {
                "num_train_positive": int(len(split.train_positive)),
                "num_val_positive": int(len(split.val_positive)),
                "num_test_positive": int(len(split.test_positive)),
                "num_eval_users": int(len(split.eval_users)),
            },
            "baseline_order_by_ndcg": cls._baseline_order(baseline_metrics, ranking_top_k),
        }

        artifact_metadata = {
            "schemaVersion": ARTIFACT_SCHEMA_VERSION,
            "packageVersion": PACKAGE_VERSION,
            "trainedAtUTC": datetime.now(timezone.utc).isoformat(),
            "pythonVersion": platform.python_version(),
            "modelType": "Pipeline(StandardScaler, LogisticRegression)",
            "featureCount": len(feature_store.feature_names),
        }

        return cls(
            feature_store=feature_store,
            candidate_generator=candidate_generator,
            ranker=ranker,
            metrics=metrics,
            baseline_metrics=baseline_metrics,
            config=config,
            dataset_summary=summarize_dataset(bundle.movies, bundle.ratings),
            train_history=train_history,
            artifact_metadata=artifact_metadata,
        )

    @staticmethod
    def _baseline_metric_block(
        predictions: dict[int, list[int]],
        ground_truth: dict[int, int],
        ranking_top_k: int,
        catalog_size: int,
    ) -> dict[str, float]:
        metrics = evaluate_ranking(predictions, ground_truth, k=ranking_top_k)
        metrics[f"catalog_coverage@{ranking_top_k}"] = catalog_coverage(
            predictions,
            catalog_size=catalog_size,
            k=ranking_top_k,
        )
        return metrics

    @staticmethod
    def _baseline_order(
        baseline_metrics: dict[str, dict[str, float]],
        ranking_top_k: int,
    ) -> list[dict[str, float | str]]:
        key = f"ndcg@{ranking_top_k}"
        ordered = sorted(
            (
                {
                    "name": name,
                    key: float(metrics.get(key, 0.0)),
                    f"hit_rate@{ranking_top_k}": float(metrics.get(f"hit_rate@{ranking_top_k}", 0.0)),
                }
                for name, metrics in baseline_metrics.items()
            ),
            key=lambda row: (-float(row[key]), row["name"]),
        )
        return ordered

    @staticmethod
    def _build_training_examples(
        *,
        val_positive: pd.DataFrame,
        feature_store: FeatureStore,
        candidate_generator: HybridCandidateGenerator,
        candidate_pool_size: int,
        negative_samples: int,
        hard_negative_ratio: float,
        random_state: int,
    ) -> tuple[list[FeatureRow], list[int], dict[str, Any]]:
        rng = random.Random(random_state)

        training_rows: list[FeatureRow] = []
        training_labels: list[int] = []

        hard_negative_rows = 0
        explicit_negative_rows = 0
        fallback_negative_rows = 0
        positive_rows = 0

        all_items = list(feature_store.item_ids)

        for _, row in val_positive.iterrows():
            user_id = int(row["userId"])
            positive_movie_id = int(row["movieId"])
            state = candidate_generator.get_user_state(user_id)
            context = feature_store.build_user_context(user_id)
            candidates = candidate_generator.generate_from_state(state, top_k=candidate_pool_size, mode="hybrid")
            candidate_map = {candidate.movie_id: candidate for candidate in candidates}

            positive_candidate = candidate_map.get(positive_movie_id)
            if positive_candidate is None:
                positive_candidate = candidate_generator.score_movie_from_state(state, positive_movie_id)
            training_rows.append(feature_store.build_feature_row_from_context(context, positive_candidate))
            training_labels.append(1)
            positive_rows += 1

            selected_negatives: list[int] = []
            hard_limit = max(1, int(round(negative_samples * hard_negative_ratio)))
            hard_candidates = [candidate.movie_id for candidate in candidates if candidate.movie_id != positive_movie_id]
            for movie_id in hard_candidates:
                if movie_id not in selected_negatives:
                    selected_negatives.append(int(movie_id))
                    hard_negative_rows += 1
                if len(selected_negatives) >= hard_limit:
                    break

            explicit_limit = max(0, negative_samples // 4)
            explicit_pool = list(candidate_generator.user_disliked_items.get(user_id, set()))
            rng.shuffle(explicit_pool)
            explicit_added = 0
            for movie_id in explicit_pool:
                if len(selected_negatives) >= negative_samples or explicit_added >= explicit_limit:
                    break
                if movie_id == positive_movie_id or movie_id in selected_negatives:
                    continue
                selected_negatives.append(int(movie_id))
                explicit_negative_rows += 1
                explicit_added += 1

            blocked = set(state.seen_items) | set(state.disliked_items) | set(selected_negatives) | {positive_movie_id}
            for movie_id in candidate_generator.popularity_ranking:
                if len(selected_negatives) >= negative_samples:
                    break
                if movie_id in blocked:
                    continue
                selected_negatives.append(int(movie_id))
                fallback_negative_rows += 1
                blocked.add(int(movie_id))

            if len(selected_negatives) < negative_samples:
                random_fill = [
                    int(movie_id)
                    for movie_id in all_items
                    if int(movie_id) not in blocked
                ]
                rng.shuffle(random_fill)
                for movie_id in random_fill:
                    if len(selected_negatives) >= negative_samples:
                        break
                    selected_negatives.append(int(movie_id))
                    fallback_negative_rows += 1
                    blocked.add(int(movie_id))

            for movie_id in selected_negatives[:negative_samples]:
                negative_candidate = candidate_map.get(movie_id)
                if negative_candidate is None:
                    negative_candidate = candidate_generator.score_movie_from_state(state, movie_id)
                training_rows.append(feature_store.build_feature_row_from_context(context, negative_candidate))
                training_labels.append(0)

        training_summary = {
            "num_training_rows": int(len(training_rows)),
            "num_positive_rows": int(sum(training_labels)),
            "num_negative_rows": int(len(training_labels) - sum(training_labels)),
            "num_hard_negative_rows": int(hard_negative_rows),
            "num_explicit_negative_rows": int(explicit_negative_rows),
            "num_fallback_negative_rows": int(fallback_negative_rows),
        }
        return training_rows, training_labels, training_summary

    @staticmethod
    def _rerank_candidates_from_state(
        *,
        state: CandidateUserState,
        context: UserFeatureContext,
        feature_store: FeatureStore,
        candidate_generator: HybridCandidateGenerator,
        ranker,
        candidate_pool_size: int,
        top_k: int,
    ) -> list[dict[str, Any]]:
        candidates = candidate_generator.generate_from_state(state, top_k=candidate_pool_size, mode="hybrid")
        if not candidates:
            return []

        rows = [feature_store.build_feature_row_from_context(context, candidate) for candidate in candidates]
        X = feature_store.feature_matrix(rows)
        scores = ranker.predict_proba(X)[:, 1]

        payloads: list[dict[str, Any]] = []
        for candidate, row, score in zip(candidates, rows, scores):
            item = feature_store.movie_payload(candidate.movie_id)
            explanation = RecommenderSystem._explain_feature_row(
                feature_names=feature_store.feature_names,
                ranker=ranker,
                X=feature_store.feature_matrix([row]),
                row=row,
            )
            payloads.append(
                {
                    **item,
                    "score": float(score),
                    "cfScore": float(candidate.cf_score),
                    "contentScore": float(candidate.content_score),
                    "popularityScore": float(candidate.popularity_score),
                    "reasons": RecommenderSystem._build_reasons(
                        context=context,
                        feature_store=feature_store,
                        candidate=candidate,
                        row=row,
                    ),
                    "scoreBreakdown": {
                        "topPositiveFeatures": explanation["topPositiveFeatures"],
                        "topNegativeFeatures": explanation["topNegativeFeatures"],
                    },
                }
            )

        payloads.sort(key=lambda row: (-row["score"], row["movieId"]))
        return payloads[:top_k]

    @staticmethod
    def _build_reasons(
        *,
        context: UserFeatureContext,
        feature_store: FeatureStore,
        candidate: Candidate,
        row: FeatureRow,
    ) -> list[str]:
        reasons: list[str] = []
        movie_meta = feature_store.item_meta.get(candidate.movie_id, {})
        candidate_genres = set(movie_meta.get("genres", []))

        matched_genres = [genre for genre in context.top_genres if genre in candidate_genres]
        if matched_genres:
            reasons.append(f"선호 장르와 일치: {', '.join(matched_genres[:2])}")

        avoided_dislike_genres = [genre for genre in context.dislike_top_genres if genre not in candidate_genres]
        if context.dislike_top_genres and avoided_dislike_genres:
            reasons.append("저평점 장르와 겹침이 낮음")

        if row.features.get("recent_max_genre_similarity", 0.0) >= 0.8:
            reasons.append("최근에 본 작품과 장르 유사도가 높음")

        if candidate.supporting_items:
            titles = []
            for movie_id in candidate.supporting_items[:2]:
                support_meta = feature_store.item_meta.get(movie_id, {})
                title = support_meta.get("title")
                if title:
                    titles.append(str(title))
            if titles:
                reasons.append(f"비슷하게 본 작품 기반: {', '.join(titles)}")

        if candidate.popularity_score > 0.7:
            reasons.append("전체 사용자 상호작용이 많은 인기 작품")

        if not reasons:
            reasons.append("후보 생성 점수와 랭킹 특징의 조합이 높음")
        return reasons

    @staticmethod
    def _get_model_components(ranker) -> tuple[Any, Any]:
        if hasattr(ranker, "named_steps"):
            return ranker.named_steps["scaler"], ranker.named_steps["model"]
        raise TypeError("ranker 는 sklearn Pipeline 이어야 합니다.")

    @staticmethod
    def _explain_feature_row(
        *,
        feature_names: list[str],
        ranker,
        X: np.ndarray,
        row: FeatureRow,
    ) -> dict[str, Any]:
        scaler, model = RecommenderSystem._get_model_components(ranker)
        X_scaled = scaler.transform(X)
        contributions = X_scaled[0] * model.coef_[0]

        feature_entries = []
        for idx, feature_name in enumerate(feature_names):
            feature_entries.append(
                {
                    "name": feature_name,
                    "value": float(row.features[feature_name]),
                    "contribution": float(contributions[idx]),
                    "coefficient": float(model.coef_[0][idx]),
                }
            )

        positive_entries = [entry for entry in feature_entries if entry["contribution"] > 0]
        negative_entries = [entry for entry in feature_entries if entry["contribution"] < 0]
        positive_entries.sort(key=lambda entry: (-entry["contribution"], entry["name"]))
        negative_entries.sort(key=lambda entry: (entry["contribution"], entry["name"]))

        return {
            "intercept": float(model.intercept_[0]),
            "topPositiveFeatures": positive_entries[:5],
            "topNegativeFeatures": negative_entries[:5],
        }

    def recommend_for_user(self, user_id: int, top_k: int = 10) -> dict[str, Any]:
        user_id = int(user_id)
        state = self.candidate_generator.get_user_state(user_id)
        if not state.positive_items:
            fallback_items = self.candidate_generator.generate_from_state(state, top_k=top_k, mode="popularity")
            items = []
            for candidate in fallback_items[:top_k]:
                payload = self.feature_store.movie_payload(candidate.movie_id)
                payload.update(
                    {
                        "score": float(candidate.base_score),
                        "cfScore": 0.0,
                        "contentScore": 0.0,
                        "popularityScore": float(candidate.popularity_score),
                        "reasons": ["콜드스타트 fallback: 전체 상호작용 인기 기반"],
                        "scoreBreakdown": {
                            "topPositiveFeatures": [
                                {
                                    "name": "popularity_score",
                                    "value": float(candidate.popularity_score),
                                    "contribution": float(candidate.popularity_score),
                                    "coefficient": 1.0,
                                }
                            ],
                            "topNegativeFeatures": [],
                        },
                    }
                )
                items.append(payload)
            return {"userId": user_id, "items": items, "coldStart": True}

        context = self.feature_store.build_user_context(user_id)
        items = self._rerank_candidates_from_state(
            state=state,
            context=context,
            feature_store=self.feature_store,
            candidate_generator=self.candidate_generator,
            ranker=self.ranker,
            candidate_pool_size=int(self.config["candidate_pool_size"]),
            top_k=top_k,
        )
        return {"userId": user_id, "items": items, "coldStart": False}

    def _build_seed_state_and_context(
        self,
        seed_movie_ids: list[int],
    ) -> tuple[CandidateUserState, UserFeatureContext, list[int]]:
        valid_seed_movie_ids = [
            int(movie_id)
            for movie_id in seed_movie_ids
            if int(movie_id) in self.feature_store.item_id_to_idx
        ]
        context = self.feature_store.build_seed_context(valid_seed_movie_ids)
        if context.profile is not None:
            content_scores = np.asarray(self.feature_store.item_genre_matrix @ context.profile).reshape(-1)
        else:
            content_scores = None
        state = self.candidate_generator.make_state(
            user_id=None,
            positive_items=valid_seed_movie_ids,
            seen_items=valid_seed_movie_ids,
            disliked_items=[],
            item_ratings={movie_id: 5.0 for movie_id in valid_seed_movie_ids},
            content_scores=content_scores,
        )
        return state, context, valid_seed_movie_ids

    def recommend_for_seed_items(self, seed_movie_ids: list[int], top_k: int = 10) -> dict[str, Any]:
        state, context, valid_seed_movie_ids = self._build_seed_state_and_context(seed_movie_ids)
        if not valid_seed_movie_ids:
            return {"seedMovieIds": [], "items": [], "coldStart": True}

        items = self._rerank_candidates_from_state(
            state=state,
            context=context,
            feature_store=self.feature_store,
            candidate_generator=self.candidate_generator,
            ranker=self.ranker,
            candidate_pool_size=int(self.config["candidate_pool_size"]),
            top_k=top_k,
        )
        return {"seedMovieIds": valid_seed_movie_ids, "items": items, "coldStart": False}

    def explain_for_user(self, user_id: int, movie_id: int) -> dict[str, Any]:
        user_id = int(user_id)
        movie_id = int(movie_id)
        if movie_id not in self.feature_store.item_id_to_idx:
            raise KeyError(f"movie_id 를 찾을 수 없습니다: {movie_id}")

        state = self.candidate_generator.get_user_state(user_id)
        context = self.feature_store.build_user_context(user_id)
        candidate = self.candidate_generator.score_movie_from_state(state, movie_id)
        row = self.feature_store.build_feature_row_from_context(context, candidate)
        X = self.feature_store.feature_matrix([row])
        score = float(self.ranker.predict_proba(X)[0, 1])
        explanation = self._explain_feature_row(
            feature_names=self.feature_store.feature_names,
            ranker=self.ranker,
            X=X,
            row=row,
        )
        return {
            "userId": user_id,
            "movie": self.feature_store.movie_payload(movie_id),
            "score": score,
            "reasons": self._build_reasons(context=context, feature_store=self.feature_store, candidate=candidate, row=row),
            "featureValues": row.features,
            **explanation,
        }

    def explain_for_seed_items(self, seed_movie_ids: list[int], movie_id: int) -> dict[str, Any]:
        movie_id = int(movie_id)
        if movie_id not in self.feature_store.item_id_to_idx:
            raise KeyError(f"movie_id 를 찾을 수 없습니다: {movie_id}")

        state, context, valid_seed_movie_ids = self._build_seed_state_and_context(seed_movie_ids)
        candidate = self.candidate_generator.score_movie_from_state(state, movie_id)
        row = self.feature_store.build_feature_row_from_context(context, candidate)
        X = self.feature_store.feature_matrix([row])
        score = float(self.ranker.predict_proba(X)[0, 1])
        explanation = self._explain_feature_row(
            feature_names=self.feature_store.feature_names,
            ranker=self.ranker,
            X=X,
            row=row,
        )
        return {
            "seedMovieIds": valid_seed_movie_ids,
            "movie": self.feature_store.movie_payload(movie_id),
            "score": score,
            "reasons": self._build_reasons(context=context, feature_store=self.feature_store, candidate=candidate, row=row),
            "featureValues": row.features,
            **explanation,
        }

    def save(self, artifact_path: str | Path) -> Path:
        artifact_path = Path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, artifact_path)
        return artifact_path



def train_and_save(
    data_dir: str | Path,
    artifact_path: str | Path,
    **kwargs,
) -> RecommenderSystem:
    system = RecommenderSystem.fit_from_dir(data_dir, **kwargs)
    system.save(artifact_path)
    return system
