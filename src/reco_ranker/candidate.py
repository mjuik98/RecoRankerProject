from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors


@dataclass(slots=True)
class Candidate:
    movie_id: int
    cf_score: float
    content_score: float
    popularity_score: float
    base_score: float
    supporting_items: list[int] = field(default_factory=list)


@dataclass(slots=True)
class CandidateUserState:
    user_id: int | None
    positive_items: list[int]
    seen_items: set[int]
    disliked_items: set[int]
    item_ratings: dict[int, float]
    content_scores: np.ndarray | None


class HybridCandidateGenerator:
    """협업 필터링 + 콘텐츠 점수를 합친 후보 생성기.

    개선점:
    - 전체 본 아이템(seen_all) 기본 제외
    - 명시적 저평점(disliked_items) 보관
    - seed 추천용 stateless profile scoring 지원
    - popularity / cf / content / hybrid baseline 별도 제공
    """

    def __init__(
        self,
        n_neighbors: int = 40,
        cf_weight: float = 1.0,
        content_weight: float = 0.35,
        popularity_weight: float = 0.1,
        dislike_threshold: float = 3.0,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.cf_weight = cf_weight
        self.content_weight = content_weight
        self.popularity_weight = popularity_weight
        self.dislike_threshold = dislike_threshold

        self.user_positive_items: dict[int, list[int]] = {}
        self.user_seen_all: dict[int, set[int]] = {}
        self.user_disliked_items: dict[int, set[int]] = {}
        self.user_to_item_ratings: dict[int, dict[int, float]] = {}

        self.item_popularity: dict[int, int] = {}
        self.popularity_ranking: list[int] = []

        self.item_id_to_idx: dict[int, int] = {}
        self.idx_to_item_id: dict[int, int] = {}
        self.item_neighbors: dict[int, list[tuple[int, float]]] = {}

        self.user_content_scores: dict[int, np.ndarray] = {}
        self.all_item_ids: list[int] = []

    def fit(
        self,
        train_all: pd.DataFrame,
        train_positive: pd.DataFrame,
        user_content_profiles: dict[int, np.ndarray],
        item_content_matrix: np.ndarray,
        item_ids: list[int],
    ) -> "HybridCandidateGenerator":
        if train_positive.empty:
            raise ValueError("train_positive 가 비어 있습니다.")

        train_all = train_all.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)
        train_positive = train_positive.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)

        self.all_item_ids = sorted(int(movie_id) for movie_id in item_ids)
        self.item_id_to_idx = {movie_id: idx for idx, movie_id in enumerate(self.all_item_ids)}
        self.idx_to_item_id = {idx: movie_id for movie_id, idx in self.item_id_to_idx.items()}

        grouped_positive = train_positive.groupby("userId", sort=False)
        self.user_positive_items = {
            int(user_id): group["movieId"].astype(int).tolist()
            for user_id, group in grouped_positive
        }

        grouped_all = train_all.groupby("userId", sort=False)
        self.user_seen_all = {
            int(user_id): set(group["movieId"].astype(int).tolist())
            for user_id, group in grouped_all
        }
        self.user_to_item_ratings = {
            int(user_id): {
                int(movie_id): float(rating)
                for movie_id, rating in zip(group["movieId"], group["rating"])
            }
            for user_id, group in grouped_all
        }
        self.user_disliked_items = {
            int(user_id): set(
                group.loc[group["rating"] <= self.dislike_threshold, "movieId"].astype(int).tolist()
            )
            for user_id, group in grouped_all
        }

        self.item_popularity = (
            train_all.groupby("movieId")["userId"].size().astype(int).to_dict()
        )
        self.popularity_ranking = [
            int(movie_id)
            for movie_id, _ in sorted(
                self.item_popularity.items(), key=lambda pair: (-pair[1], pair[0])
            )
        ]

        self._fit_item_neighbors(train_positive)
        self._fit_user_content_scores(user_content_profiles, item_content_matrix)
        return self

    def _fit_item_neighbors(self, train_positive: pd.DataFrame) -> None:
        user_ids = sorted(train_positive["userId"].astype(int).unique().tolist())
        item_ids = self.all_item_ids
        user_id_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}

        rows = train_positive["movieId"].map(self.item_id_to_idx).to_numpy()
        cols = train_positive["userId"].map(user_id_to_idx).to_numpy()
        values = train_positive["rating"].astype(float).to_numpy()

        matrix = sparse.csr_matrix(
            (values, (rows, cols)), shape=(len(item_ids), len(user_ids))
        )
        if matrix.shape[0] == 0:
            self.item_neighbors = {}
            return

        n_neighbors = min(self.n_neighbors + 1, max(matrix.shape[0], 1))
        model = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=n_neighbors)
        model.fit(matrix)
        distances, indices = model.kneighbors(matrix, return_distance=True)

        item_neighbors: dict[int, list[tuple[int, float]]] = {}
        for item_idx, (neighbor_indices, neighbor_distances) in enumerate(zip(indices, distances)):
            pairs: list[tuple[int, float]] = []
            for neighbor_idx, distance in zip(neighbor_indices[1:], neighbor_distances[1:]):
                similarity = max(0.0, 1.0 - float(distance))
                if similarity <= 0:
                    continue
                neighbor_item_id = self.idx_to_item_id[int(neighbor_idx)]
                pairs.append((neighbor_item_id, similarity))
            item_id = self.idx_to_item_id[item_idx]
            item_neighbors[item_id] = pairs
        self.item_neighbors = item_neighbors

    def _fit_user_content_scores(
        self,
        user_content_profiles: dict[int, np.ndarray],
        item_content_matrix: np.ndarray,
    ) -> None:
        for user_id, user_vector in user_content_profiles.items():
            scores = item_content_matrix @ user_vector
            self.user_content_scores[int(user_id)] = np.asarray(scores).reshape(-1)

    def get_user_state(self, user_id: int) -> CandidateUserState:
        user_id = int(user_id)
        return CandidateUserState(
            user_id=user_id,
            positive_items=list(self.user_positive_items.get(user_id, [])),
            seen_items=set(self.user_seen_all.get(user_id, set())),
            disliked_items=set(self.user_disliked_items.get(user_id, set())),
            item_ratings=dict(self.user_to_item_ratings.get(user_id, {})),
            content_scores=self.user_content_scores.get(user_id),
        )

    def make_state(
        self,
        *,
        positive_items: Iterable[int],
        seen_items: Iterable[int] | None = None,
        disliked_items: Iterable[int] | None = None,
        item_ratings: dict[int, float] | None = None,
        content_scores: np.ndarray | None = None,
        user_id: int | None = None,
    ) -> CandidateUserState:
        return CandidateUserState(
            user_id=user_id,
            positive_items=[int(movie_id) for movie_id in positive_items],
            seen_items=set(int(movie_id) for movie_id in (seen_items or [])),
            disliked_items=set(int(movie_id) for movie_id in (disliked_items or [])),
            item_ratings={int(movie_id): float(rating) for movie_id, rating in (item_ratings or {}).items()},
            content_scores=None if content_scores is None else np.asarray(content_scores).reshape(-1),
        )

    def generate(self, user_id: int, top_k: int = 100) -> list[Candidate]:
        return self.generate_from_state(self.get_user_state(user_id), top_k=top_k, mode="hybrid")

    def generate_cf(self, user_id: int, top_k: int = 100) -> list[Candidate]:
        return self.generate_from_state(self.get_user_state(user_id), top_k=top_k, mode="cf")

    def generate_content(self, user_id: int, top_k: int = 100) -> list[Candidate]:
        return self.generate_from_state(self.get_user_state(user_id), top_k=top_k, mode="content")

    def generate_popularity(self, user_id: int, top_k: int = 100) -> list[Candidate]:
        return self.generate_from_state(self.get_user_state(user_id), top_k=top_k, mode="popularity")

    def generate_from_state(
        self,
        state: CandidateUserState,
        *,
        top_k: int = 100,
        mode: str = "hybrid",
    ) -> list[Candidate]:
        blocked_items = set(state.seen_items) | set(state.disliked_items)

        if mode == "popularity":
            return self._popular_fallback(blocked_items=blocked_items, top_k=top_k)

        cf_scores, supporting_items = self._compute_cf_scores(state, blocked_items)
        content_scores = self._compute_content_scores(state, blocked_items)
        max_pop = max(self.item_popularity.values()) if self.item_popularity else 1
        popularity_scores = {
            movie_id: self.item_popularity.get(movie_id, 0) / max_pop
            for movie_id in self.all_item_ids
            if movie_id not in blocked_items
        }

        if mode == "cf":
            candidate_ids = set(cf_scores)
        elif mode == "content":
            candidate_ids = set(content_scores)
        elif mode == "hybrid":
            candidate_ids = set(cf_scores) | set(content_scores)
        else:
            raise ValueError(f"지원하지 않는 mode 입니다: {mode}")

        if not candidate_ids and not state.positive_items:
            return self._popular_fallback(blocked_items=blocked_items, top_k=top_k)

        if len(candidate_ids) < top_k:
            for movie_id in self.popularity_ranking:
                if movie_id in blocked_items:
                    continue
                candidate_ids.add(movie_id)
                if len(candidate_ids) >= max(top_k * 2, top_k):
                    break

        candidates: list[Candidate] = []
        for movie_id in candidate_ids:
            candidate = Candidate(
                movie_id=int(movie_id),
                cf_score=float(cf_scores.get(movie_id, 0.0)),
                content_score=float(content_scores.get(movie_id, 0.0)),
                popularity_score=float(popularity_scores.get(movie_id, 0.0)),
                base_score=0.0,
                supporting_items=[int(src) for src, _ in sorted(supporting_items.get(movie_id, []), key=lambda pair: pair[1], reverse=True)[:3]],
            )
            candidate.base_score = float(self._combine_scores(candidate, mode=mode))
            candidates.append(candidate)

        candidates.sort(key=lambda candidate: (-candidate.base_score, candidate.movie_id))
        return candidates[:top_k]

    def _combine_scores(self, candidate: Candidate, *, mode: str) -> float:
        if mode == "cf":
            return float(candidate.cf_score)
        if mode == "content":
            return float(candidate.content_score)
        if mode == "popularity":
            return float(candidate.popularity_score)
        return float(
            self.cf_weight * candidate.cf_score
            + self.content_weight * candidate.content_score
            + self.popularity_weight * candidate.popularity_score
        )

    def _compute_cf_scores(
        self,
        state: CandidateUserState,
        blocked_items: set[int],
    ) -> tuple[defaultdict[int, float], defaultdict[int, list[tuple[int, float]]]]:
        cf_scores: defaultdict[int, float] = defaultdict(float)
        supporting_items: defaultdict[int, list[tuple[int, float]]] = defaultdict(list)
        if not state.positive_items:
            return cf_scores, supporting_items

        for source_movie_id in state.positive_items:
            source_weight = max(1.0, state.item_ratings.get(int(source_movie_id), 1.0) - 2.5)
            for candidate_movie_id, similarity in self.item_neighbors.get(int(source_movie_id), []):
                if int(candidate_movie_id) in blocked_items:
                    continue
                contribution = float(similarity) * float(source_weight)
                cf_scores[int(candidate_movie_id)] += contribution
                supporting_items[int(candidate_movie_id)].append((int(source_movie_id), contribution))
        return cf_scores, supporting_items

    def _compute_content_scores(
        self,
        state: CandidateUserState,
        blocked_items: set[int],
    ) -> dict[int, float]:
        content_score_vector = state.content_scores
        content_scores: dict[int, float] = {}
        if content_score_vector is None:
            return content_scores

        for idx, raw_score in enumerate(content_score_vector):
            movie_id = self.idx_to_item_id[idx]
            if movie_id in blocked_items:
                continue
            if raw_score <= 0:
                continue
            content_scores[int(movie_id)] = float(raw_score)
        return content_scores

    def score_movie(self, user_id: int, movie_id: int) -> Candidate:
        return self.score_movie_from_state(self.get_user_state(user_id), movie_id)

    def score_movie_from_state(
        self,
        state: CandidateUserState,
        movie_id: int,
    ) -> Candidate:
        movie_id = int(movie_id)
        cf_score = 0.0
        supports: list[tuple[int, float]] = []

        for source_movie_id in state.positive_items:
            source_weight = max(1.0, state.item_ratings.get(int(source_movie_id), 1.0) - 2.5)
            for neighbor_movie_id, similarity in self.item_neighbors.get(int(source_movie_id), []):
                if int(neighbor_movie_id) == movie_id:
                    contribution = float(similarity) * float(source_weight)
                    cf_score += contribution
                    supports.append((int(source_movie_id), contribution))

        content_score = 0.0
        if state.content_scores is not None and movie_id in self.item_id_to_idx:
            content_score = float(state.content_scores[self.item_id_to_idx[movie_id]])

        max_pop = max(self.item_popularity.values()) if self.item_popularity else 1
        popularity_score = float(self.item_popularity.get(movie_id, 0) / max_pop)

        supports.sort(key=lambda pair: pair[1], reverse=True)
        candidate = Candidate(
            movie_id=movie_id,
            cf_score=float(cf_score),
            content_score=float(content_score),
            popularity_score=float(popularity_score),
            base_score=0.0,
            supporting_items=[source_movie_id for source_movie_id, _ in supports[:3]],
        )
        candidate.base_score = float(self._combine_scores(candidate, mode="hybrid"))
        return candidate

    def _popular_fallback(self, blocked_items: set[int], top_k: int) -> list[Candidate]:
        candidates: list[Candidate] = []
        max_pop = max(self.item_popularity.values()) if self.item_popularity else 1
        for movie_id in self.popularity_ranking:
            if int(movie_id) in blocked_items:
                continue
            popularity_score = self.item_popularity.get(int(movie_id), 0) / max_pop
            candidate = Candidate(
                movie_id=int(movie_id),
                cf_score=0.0,
                content_score=0.0,
                popularity_score=float(popularity_score),
                base_score=float(popularity_score),
                supporting_items=[],
            )
            candidates.append(candidate)
            if len(candidates) >= top_k:
                break
        return candidates
