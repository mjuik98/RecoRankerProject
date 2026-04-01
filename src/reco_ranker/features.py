from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

from .candidate import Candidate


@dataclass(slots=True)
class FeatureRow:
    user_id: int | None
    movie_id: int
    features: dict[str, float]


@dataclass(slots=True)
class UserFeatureContext:
    user_id: int | None
    profile: np.ndarray | None
    binary_profile: np.ndarray | None
    dislike_profile: np.ndarray | None
    dislike_binary_profile: np.ndarray | None
    mean_year: float
    activity: int
    top_genres: list[str]
    dislike_top_genres: list[str]
    mean_rating: float
    recent_positive_items: list[int]


class FeatureStore:
    """유저/아이템 정적 특징과 on-the-fly 특징을 계산한다."""

    feature_names = [
        "cf_score",
        "content_score",
        "popularity_score",
        "base_candidate_score",
        "item_popularity_log",
        "novelty_score",
        "item_avg_rating",
        "item_rating_bias",
        "user_mean_rating",
        "user_mean_rating_bias",
        "genre_cosine",
        "genre_overlap_count",
        "dislike_genre_cosine",
        "dislike_genre_overlap_count",
        "recent_max_genre_similarity",
        "recent_mean_genre_similarity",
        "year_distance",
        "user_activity_log",
        "item_genre_count",
        "candidate_support_count",
        "is_candidate_from_cf",
        "is_candidate_from_content",
    ]

    def __init__(self, recent_window: int = 5, dislike_threshold: float = 3.0) -> None:
        self.recent_window = recent_window
        self.dislike_threshold = dislike_threshold

        self.movies: pd.DataFrame | None = None
        self.ratings: pd.DataFrame | None = None

        self.mlb = MultiLabelBinarizer()
        self.genre_names: list[str] = []

        self.item_ids: list[int] = []
        self.item_id_to_idx: dict[int, int] = {}

        self.item_genre_matrix: np.ndarray | None = None
        self.item_genre_binary_matrix: np.ndarray | None = None
        self.item_norms: np.ndarray | None = None
        self.item_meta: dict[int, dict[str, object]] = {}
        self.item_avg_rating: dict[int, float] = {}
        self.item_popularity: dict[int, int] = {}

        self.user_profiles: dict[int, np.ndarray] = {}
        self.user_binary_profiles: dict[int, np.ndarray] = {}
        self.user_dislike_profiles: dict[int, np.ndarray] = {}
        self.user_dislike_binary_profiles: dict[int, np.ndarray] = {}
        self.user_mean_year: dict[int, float] = {}
        self.user_activity: dict[int, int] = {}
        self.user_top_genres: dict[int, list[str]] = {}
        self.user_dislike_top_genres: dict[int, list[str]] = {}
        self.user_mean_rating: dict[int, float] = {}
        self.user_recent_positive_items: dict[int, list[int]] = {}

        self.global_mean_year: float = 2000.0
        self.global_item_avg_rating: float = 3.5

    def fit(
        self,
        movies: pd.DataFrame,
        train_all: pd.DataFrame,
        train_positive: pd.DataFrame,
    ) -> "FeatureStore":
        movies = movies.sort_values(["movieId"]).reset_index(drop=True).copy()
        train_all = train_all.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True).copy()
        train_positive = train_positive.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True).copy()

        self.movies = movies
        self.ratings = train_all

        self.item_ids = movies["movieId"].astype(int).tolist()
        self.item_id_to_idx = {movie_id: idx for idx, movie_id in enumerate(self.item_ids)}

        self.genre_names = sorted({genre for genres in movies["genre_list"] for genre in genres})
        genre_matrix = self.mlb.fit_transform(movies["genre_list"]).astype(float)
        if genre_matrix.size == 0:
            genre_matrix = np.zeros((len(movies), 1), dtype=float)
        self.item_genre_matrix = np.asarray(genre_matrix, dtype=float)
        self.item_genre_binary_matrix = (self.item_genre_matrix > 0).astype(float)
        self.item_norms = np.linalg.norm(self.item_genre_matrix, axis=1)

        for _, row in movies.iterrows():
            movie_id = int(row["movieId"])
            self.item_meta[movie_id] = {
                "title": row["title"],
                "genres": list(row["genre_list"]),
                "year": float(row["year"]),
            }

        self.global_mean_year = float(np.nanmean(movies["year"]))
        self.global_item_avg_rating = float(train_all["rating"].mean()) if not train_all.empty else 3.5
        self.item_avg_rating = (
            train_all.groupby("movieId")["rating"].mean().astype(float).to_dict()
            if not train_all.empty
            else {}
        )
        self.item_popularity = (
            train_all.groupby("movieId")["userId"].size().astype(int).to_dict()
            if not train_all.empty
            else {}
        )
        self.user_mean_rating = (
            train_all.groupby("userId")["rating"].mean().astype(float).to_dict()
            if not train_all.empty
            else {}
        )

        movies_indexed = movies.set_index("movieId")

        for user_id, group in train_positive.groupby("userId", sort=False):
            user_id = int(user_id)
            item_ids = group["movieId"].astype(int).tolist()
            item_indices = [self.item_id_to_idx[item_id] for item_id in item_ids if item_id in self.item_id_to_idx]
            if not item_indices:
                continue

            weights = group["rating"].astype(float).to_numpy()
            genre_vectors = self.item_genre_matrix[item_indices]
            weighted_profile = (genre_vectors * weights[:, None]).sum(axis=0)
            profile = self._normalize_vector(weighted_profile)
            binary_profile = (weighted_profile > 0).astype(float)

            years = movies_indexed.loc[item_ids, "year"].astype(float).to_numpy()
            self.user_profiles[user_id] = profile
            self.user_binary_profiles[user_id] = binary_profile
            self.user_mean_year[user_id] = float(np.nanmean(years)) if len(years) else self.global_mean_year
            self.user_activity[user_id] = int(len(item_ids))
            self.user_top_genres[user_id] = self._top_genres(weighted_profile)
            self.user_recent_positive_items[user_id] = item_ids[-self.recent_window :]

        disliked = train_all.loc[train_all["rating"] <= self.dislike_threshold].copy()
        for user_id, group in disliked.groupby("userId", sort=False):
            user_id = int(user_id)
            item_ids = group["movieId"].astype(int).tolist()
            item_indices = [self.item_id_to_idx[item_id] for item_id in item_ids if item_id in self.item_id_to_idx]
            if not item_indices:
                continue

            weights = (self.dislike_threshold + 1.0 - group["rating"].astype(float).to_numpy()).clip(min=0.5)
            genre_vectors = self.item_genre_matrix[item_indices]
            weighted_profile = (genre_vectors * weights[:, None]).sum(axis=0)
            self.user_dislike_profiles[user_id] = self._normalize_vector(weighted_profile)
            self.user_dislike_binary_profiles[user_id] = (weighted_profile > 0).astype(float)
            self.user_dislike_top_genres[user_id] = self._top_genres(weighted_profile)

        return self

    def build_user_context(self, user_id: int) -> UserFeatureContext:
        user_id = int(user_id)
        return UserFeatureContext(
            user_id=user_id,
            profile=self.user_profiles.get(user_id),
            binary_profile=self.user_binary_profiles.get(user_id),
            dislike_profile=self.user_dislike_profiles.get(user_id),
            dislike_binary_profile=self.user_dislike_binary_profiles.get(user_id),
            mean_year=float(self.user_mean_year.get(user_id, self.global_mean_year)),
            activity=int(self.user_activity.get(user_id, 0)),
            top_genres=list(self.user_top_genres.get(user_id, [])),
            dislike_top_genres=list(self.user_dislike_top_genres.get(user_id, [])),
            mean_rating=float(self.user_mean_rating.get(user_id, self.global_item_avg_rating)),
            recent_positive_items=list(self.user_recent_positive_items.get(user_id, [])),
        )

    def build_seed_context(self, seed_movie_ids: list[int]) -> UserFeatureContext:
        valid_movie_ids = [
            int(movie_id)
            for movie_id in seed_movie_ids
            if int(movie_id) in self.item_id_to_idx
        ]
        if not valid_movie_ids:
            return UserFeatureContext(
                user_id=None,
                profile=None,
                binary_profile=None,
                dislike_profile=None,
                dislike_binary_profile=None,
                mean_year=self.global_mean_year,
                activity=0,
                top_genres=[],
                dislike_top_genres=[],
                mean_rating=self.global_item_avg_rating,
                recent_positive_items=[],
            )

        item_indices = [self.item_id_to_idx[movie_id] for movie_id in valid_movie_ids]
        genre_vectors = self.item_genre_matrix[item_indices]
        weighted_profile = genre_vectors.sum(axis=0)
        profile = self._normalize_vector(weighted_profile)
        binary_profile = (weighted_profile > 0).astype(float)
        years = [
            float(self.item_meta[movie_id]["year"])
            for movie_id in valid_movie_ids
            if movie_id in self.item_meta
        ]
        return UserFeatureContext(
            user_id=None,
            profile=profile,
            binary_profile=binary_profile,
            dislike_profile=None,
            dislike_binary_profile=None,
            mean_year=float(np.mean(years)) if years else self.global_mean_year,
            activity=len(valid_movie_ids),
            top_genres=self._top_genres(weighted_profile),
            dislike_top_genres=[],
            mean_rating=self.global_item_avg_rating,
            recent_positive_items=valid_movie_ids[-self.recent_window :],
        )

    def build_feature_row(self, user_id: int, candidate: Candidate) -> FeatureRow:
        return self.build_feature_row_from_context(self.build_user_context(user_id), candidate)

    def build_feature_row_from_context(
        self,
        context: UserFeatureContext,
        candidate: Candidate,
    ) -> FeatureRow:
        movie_id = int(candidate.movie_id)
        item_idx = self.item_id_to_idx[movie_id]
        item_genres = self.item_genre_matrix[item_idx]
        item_binary = self.item_genre_binary_matrix[item_idx]
        item_norm = float(self.item_norms[item_idx]) if self.item_norms is not None else 0.0
        item_meta = self.item_meta[movie_id]
        item_year = float(item_meta["year"])

        genre_cosine = self._cosine_from_parts(item_genres, item_norm, context.profile)
        dislike_genre_cosine = self._cosine_from_parts(item_genres, item_norm, context.dislike_profile)

        genre_overlap_count = float(np.dot(item_binary, context.binary_profile)) if context.binary_profile is not None else 0.0
        dislike_genre_overlap_count = (
            float(np.dot(item_binary, context.dislike_binary_profile))
            if context.dislike_binary_profile is not None
            else 0.0
        )

        recent_max_similarity = 0.0
        recent_mean_similarity = 0.0
        if context.recent_positive_items:
            sims: list[float] = []
            for recent_movie_id in context.recent_positive_items:
                if recent_movie_id not in self.item_id_to_idx:
                    continue
                recent_idx = self.item_id_to_idx[recent_movie_id]
                recent_vector = self.item_genre_matrix[recent_idx]
                recent_norm = float(self.item_norms[recent_idx]) if self.item_norms is not None else 0.0
                sims.append(self._cosine_between(item_genres, item_norm, recent_vector, recent_norm))
            if sims:
                recent_max_similarity = float(max(sims))
                recent_mean_similarity = float(np.mean(sims))

        item_popularity = int(self.item_popularity.get(movie_id, 0))
        item_avg_rating = float(self.item_avg_rating.get(movie_id, self.global_item_avg_rating))
        year_distance = abs(item_year - context.mean_year) / 100.0
        novelty_score = float(1.0 / (1.0 + np.log1p(item_popularity))) if item_popularity > 0 else 1.0

        feature_dict = {
            "cf_score": float(candidate.cf_score),
            "content_score": float(candidate.content_score),
            "popularity_score": float(candidate.popularity_score),
            "base_candidate_score": float(candidate.base_score),
            "item_popularity_log": float(np.log1p(item_popularity)),
            "novelty_score": novelty_score,
            "item_avg_rating": item_avg_rating,
            "item_rating_bias": float(item_avg_rating - self.global_item_avg_rating),
            "user_mean_rating": float(context.mean_rating),
            "user_mean_rating_bias": float(context.mean_rating - self.global_item_avg_rating),
            "genre_cosine": float(genre_cosine),
            "genre_overlap_count": float(genre_overlap_count),
            "dislike_genre_cosine": float(dislike_genre_cosine),
            "dislike_genre_overlap_count": float(dislike_genre_overlap_count),
            "recent_max_genre_similarity": float(recent_max_similarity),
            "recent_mean_genre_similarity": float(recent_mean_similarity),
            "year_distance": float(year_distance),
            "user_activity_log": float(np.log1p(context.activity)),
            "item_genre_count": float(item_genres.sum()),
            "candidate_support_count": float(len(candidate.supporting_items)),
            "is_candidate_from_cf": float(candidate.cf_score > 0),
            "is_candidate_from_content": float(candidate.content_score > 0),
        }
        return FeatureRow(user_id=context.user_id, movie_id=movie_id, features=feature_dict)

    def feature_matrix(self, rows: list[FeatureRow]) -> np.ndarray:
        if not rows:
            return np.zeros((0, len(self.feature_names)), dtype=float)
        matrix = np.array(
            [[row.features[name] for name in self.feature_names] for row in rows],
            dtype=float,
        )
        return matrix

    def movie_payload(self, movie_id: int) -> dict[str, object]:
        meta = self.item_meta.get(int(movie_id), {})
        return {
            "movieId": int(movie_id),
            "title": str(meta.get("title", "")),
            "genres": list(meta.get("genres", [])),
            "year": int(float(meta.get("year", self.global_mean_year))),
            "avgRating": float(self.item_avg_rating.get(int(movie_id), self.global_item_avg_rating)),
            "popularity": int(self.item_popularity.get(int(movie_id), 0)),
        }

    def _top_genres(self, weighted_profile: np.ndarray) -> list[str]:
        if weighted_profile.size == 0 or not hasattr(self.mlb, "classes_"):
            return []
        flat = np.asarray(weighted_profile).reshape(-1)
        top_idx = np.argsort(-flat)[:3]
        return [
            str(self.mlb.classes_[idx])
            for idx in top_idx
            if idx < len(self.mlb.classes_) and flat[idx] > 0
        ]

    @staticmethod
    def _normalize_vector(vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=float).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm <= 0:
            return vector
        return vector / norm

    @staticmethod
    def _cosine_from_parts(
        item_vector: np.ndarray,
        item_norm: float,
        profile: np.ndarray | None,
    ) -> float:
        if profile is None:
            return 0.0
        profile = np.asarray(profile, dtype=float).reshape(-1)
        profile_norm = float(np.linalg.norm(profile))
        if item_norm <= 0 or profile_norm <= 0:
            return 0.0
        return float(np.dot(item_vector, profile) / (item_norm * profile_norm))

    @staticmethod
    def _cosine_between(
        left_vector: np.ndarray,
        left_norm: float,
        right_vector: np.ndarray,
        right_norm: float,
    ) -> float:
        if left_norm <= 0 or right_norm <= 0:
            return 0.0
        return float(np.dot(left_vector, right_vector) / (left_norm * right_norm))
