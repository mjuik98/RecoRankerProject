from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd


YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")


@dataclass(slots=True)
class DatasetBundle:
    movies: pd.DataFrame
    ratings: pd.DataFrame


@dataclass(slots=True)
class TemporalSplitBundle:
    train_all: pd.DataFrame
    train_positive: pd.DataFrame
    val_positive: pd.DataFrame
    eval_all: pd.DataFrame
    eval_positive: pd.DataFrame
    test_positive: pd.DataFrame
    eval_users: list[int]



def _parse_year(title: str) -> float:
    match = YEAR_PATTERN.search(title or "")
    if not match:
        return np.nan
    return float(match.group(1))



def _normalize_genres(value: str) -> list[str]:
    if pd.isna(value) or value == "(no genres listed)":
        return []
    return [part.strip() for part in str(value).split("|") if part.strip()]



def load_movielens(data_dir: str | Path) -> DatasetBundle:
    data_dir = Path(data_dir)
    movies_path = data_dir / "movies.csv"
    ratings_path = data_dir / "ratings.csv"

    if not movies_path.exists() or not ratings_path.exists():
        raise FileNotFoundError(
            f"movies.csv 또는 ratings.csv 를 찾을 수 없습니다: {data_dir}"
        )

    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)

    required_movies = {"movieId", "title", "genres"}
    required_ratings = {"userId", "movieId", "rating", "timestamp"}
    if not required_movies.issubset(movies.columns):
        raise ValueError(f"movies.csv 컬럼이 올바르지 않습니다: {sorted(movies.columns)}")
    if not required_ratings.issubset(ratings.columns):
        raise ValueError(f"ratings.csv 컬럼이 올바르지 않습니다: {sorted(ratings.columns)}")

    movies = movies.copy()
    ratings = ratings.copy()

    movies["movieId"] = movies["movieId"].astype(int)
    movies["year"] = movies["title"].map(_parse_year)
    movies["genre_list"] = movies["genres"].map(_normalize_genres)
    movies["year"] = movies["year"].fillna(movies["year"].median())
    movies = movies.sort_values(["movieId"]).reset_index(drop=True)

    ratings["timestamp"] = pd.to_numeric(ratings["timestamp"], errors="coerce").fillna(0).astype(int)
    ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
    ratings = ratings.dropna(subset=["rating"]).copy()
    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings = ratings.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)

    return DatasetBundle(movies=movies, ratings=ratings)



def temporal_holdout_split(
    ratings: pd.DataFrame,
    positive_threshold: float = 4.0,
    min_user_positive: int = 6,
) -> TemporalSplitBundle:
    """3-way temporal split.

    - train: 마지막 2개의 positive 이전 이력
    - validation: 직전 positive 1개 (ranker 학습용)
    - test: 마지막 positive 1개 (최종 평가용)

    eval_all / eval_positive 는 validation positive 를 다시 history 에 포함하여
    test 시점 추천을 조금 더 현실적으로 평가한다.
    """

    ratings = ratings.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)

    positives = ratings.loc[ratings["rating"] >= positive_threshold].copy()
    pos_counts = positives.groupby("userId")["movieId"].size()
    eval_users = pos_counts[pos_counts >= min_user_positive].index.tolist()
    eval_users_set = set(int(user_id) for user_id in eval_users)

    train_positive_frames: list[pd.DataFrame] = []
    val_positive_frames: list[pd.DataFrame] = []
    test_positive_frames: list[pd.DataFrame] = []

    val_keys: set[tuple[int, int, int]] = set()
    test_keys: set[tuple[int, int, int]] = set()

    for user_id, group in positives.groupby("userId", sort=False):
        group = group.sort_values(["timestamp", "movieId"]).reset_index(drop=True)
        if int(user_id) in eval_users_set:
            train_rows = group.iloc[:-2]
            val_row = group.iloc[[-2]]
            test_row = group.iloc[[-1]]
            val_positive_frames.append(val_row)
            test_positive_frames.append(test_row)
            val_keys.update(
                zip(
                    val_row["userId"].astype(int),
                    val_row["movieId"].astype(int),
                    val_row["timestamp"].astype(int),
                )
            )
            test_keys.update(
                zip(
                    test_row["userId"].astype(int),
                    test_row["movieId"].astype(int),
                    test_row["timestamp"].astype(int),
                )
            )
        else:
            train_rows = group
        train_positive_frames.append(train_rows)

    train_positive = (
        pd.concat(train_positive_frames, ignore_index=True)
        if train_positive_frames
        else positives.iloc[0:0].copy()
    )
    val_positive = (
        pd.concat(val_positive_frames, ignore_index=True)
        if val_positive_frames
        else positives.iloc[0:0].copy()
    )
    test_positive = (
        pd.concat(test_positive_frames, ignore_index=True)
        if test_positive_frames
        else positives.iloc[0:0].copy()
    )

    def _key_frame(frame: pd.DataFrame) -> pd.Series:
        return list(
            zip(
                frame["userId"].astype(int),
                frame["movieId"].astype(int),
                frame["timestamp"].astype(int),
            )
        )

    rating_keys = list(
        zip(
            ratings["userId"].astype(int),
            ratings["movieId"].astype(int),
            ratings["timestamp"].astype(int),
        )
    )

    val_or_test_keys = val_keys | test_keys
    train_mask = [key not in val_or_test_keys for key in rating_keys]
    eval_mask = [key not in test_keys for key in rating_keys]

    train_all = ratings.loc[train_mask].reset_index(drop=True)
    eval_all = ratings.loc[eval_mask].reset_index(drop=True)

    eval_positive = positives.loc[[_key not in test_keys for _key in _key_frame(positives)]].reset_index(drop=True)

    return TemporalSplitBundle(
        train_all=train_all,
        train_positive=train_positive.reset_index(drop=True),
        val_positive=val_positive.reset_index(drop=True),
        eval_all=eval_all,
        eval_positive=eval_positive,
        test_positive=test_positive.reset_index(drop=True),
        eval_users=[int(user_id) for user_id in eval_users],
    )



def summarize_dataset(movies: pd.DataFrame, ratings: pd.DataFrame) -> dict[str, int | float]:
    num_movies = int(movies["movieId"].nunique())
    num_users = int(ratings["userId"].nunique())
    num_ratings = int(len(ratings))
    density = float(num_ratings / max(num_movies * num_users, 1))
    return {
        "num_movies": num_movies,
        "num_users": num_users,
        "num_ratings": num_ratings,
        "interaction_density": density,
    }



def unique_genres(movies: pd.DataFrame) -> list[str]:
    genres: set[str] = set()
    for genre_list in movies["genre_list"]:
        genres.update(genre_list)
    return sorted(genres)
