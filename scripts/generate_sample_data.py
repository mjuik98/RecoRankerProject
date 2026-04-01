from __future__ import annotations

import argparse
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd


THEMES = {
    "Action": {
        "genres": ["Action", "Adventure", "Sci-Fi"],
        "prefixes": ["Quantum", "Shadow", "Iron", "Velocity", "Nova", "Terminal"],
        "suffixes": ["Protocol", "Patrol", "Orbit", "Strike", "Reactor", "Frontier"],
    },
    "Comedy": {
        "genres": ["Comedy", "Romance"],
        "prefixes": ["Weekend", "Office", "Coffee", "Summer", "Roommate", "Holiday"],
        "suffixes": ["Disaster", "Roulette", "Hearts", "Prank", "Date", "Mixup"],
    },
    "Drama": {
        "genres": ["Drama", "Romance"],
        "prefixes": ["Winter", "Glass", "Silent", "Second", "Blue", "Little"],
        "suffixes": ["Letters", "Seasons", "Harbor", "Station", "Apartment", "Fireside"],
    },
    "Horror": {
        "genres": ["Horror", "Thriller"],
        "prefixes": ["Basement", "Night", "Red", "Dust", "Cold", "Static"],
        "suffixes": ["Whisper", "Window", "Motel", "Cemetery", "Door", "Caller"],
    },
    "Family": {
        "genres": ["Animation", "Children", "Fantasy"],
        "prefixes": ["Moonlight", "Tiny", "Rainbow", "Cloud", "Captain", "Pencil"],
        "suffixes": ["Circus", "Kingdom", "Bakery", "School", "Acorn", "Dragon"],
    },
    "Mystery": {
        "genres": ["Mystery", "Crime", "Thriller"],
        "prefixes": ["Hidden", "Midnight", "Broken", "Velvet", "Silver", "Lost"],
        "suffixes": ["Case", "Signal", "Alley", "Cipher", "Witness", "Ledger"],
    },
    "Documentary": {
        "genres": ["Documentary"],
        "prefixes": ["Planet", "City", "Ocean", "History", "Future", "Human"],
        "suffixes": ["Atlas", "Minutes", "Tides", "Archive", "Blueprint", "Stories"],
    },
}


def build_movies(num_movies_per_theme: int = 30) -> pd.DataFrame:
    rows = []
    movie_id = 1
    base_year = 1988
    for theme_idx, (theme, config) in enumerate(THEMES.items()):
        for idx in range(num_movies_per_theme):
            prefix = config["prefixes"][idx % len(config["prefixes"])]
            suffix = config["suffixes"][idx % len(config["suffixes"])]
            title = f"{prefix} {suffix} {idx + 1}"
            year = base_year + (theme_idx * 3) + idx
            rows.append(
                {
                    "movieId": movie_id,
                    "title": f"{title} ({year})",
                    "genres": "|".join(config["genres"]),
                    "theme": theme,
                }
            )
            movie_id += 1
    return pd.DataFrame(rows)



def build_ratings(
    movies: pd.DataFrame,
    *,
    num_users: int = 180,
    random_state: int = 42,
) -> pd.DataFrame:
    random.seed(random_state)
    np.random.seed(random_state)
    ratings = []
    base_ts = int(time.time()) - 60 * 60 * 24 * 365 * 2

    theme_to_movies: dict[str, list[int]] = {
        theme: movies.loc[movies["theme"] == theme, "movieId"].astype(int).tolist()
        for theme in THEMES
    }
    theme_to_genres: dict[str, set[str]] = {
        theme: set(config["genres"]) for theme, config in THEMES.items()
    }
    movie_to_theme = movies.set_index("movieId")["theme"].to_dict()
    all_movie_ids = movies["movieId"].astype(int).tolist()
    theme_names = list(THEMES.keys())

    ts = base_ts
    for user_id in range(1, num_users + 1):
        primary_themes = random.sample(theme_names, k=2)
        secondary_theme = random.choice([theme for theme in theme_names if theme not in primary_themes])

        liked_pool = sorted({movie_id for theme in primary_themes for movie_id in theme_to_movies[theme]})
        neutral_pool = theme_to_movies[secondary_theme]
        disliked_pool = [
            movie_id
            for movie_id in all_movie_ids
            if movie_to_theme[movie_id] not in set(primary_themes + [secondary_theme])
        ]

        liked_items = random.sample(liked_pool, k=min(16, len(liked_pool)))
        neutral_items = random.sample(neutral_pool, k=min(6, len(neutral_pool)))
        disliked_items = random.sample(disliked_pool, k=min(5, len(disliked_pool)))

        for movie_id in liked_items:
            ts += random.randint(1_000, 80_000)
            ratings.append(
                {
                    "userId": user_id,
                    "movieId": movie_id,
                    "rating": random.choice([4.0, 4.0, 4.5, 4.5, 5.0]),
                    "timestamp": ts,
                }
            )

        for movie_id in neutral_items:
            ts += random.randint(1_000, 80_000)
            ratings.append(
                {
                    "userId": user_id,
                    "movieId": movie_id,
                    "rating": random.choice([3.0, 3.0, 3.5, 3.5, 4.0]),
                    "timestamp": ts,
                }
            )

        for movie_id in disliked_items:
            ts += random.randint(1_000, 80_000)
            ratings.append(
                {
                    "userId": user_id,
                    "movieId": movie_id,
                    "rating": random.choice([1.5, 2.0, 2.5, 3.0]),
                    "timestamp": ts,
                }
            )

    rating_frame = pd.DataFrame(ratings).sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)
    return rating_frame



def main():
    parser = argparse.ArgumentParser(description="테스트용 샘플 MovieLens 스타일 데이터 생성")
    parser.add_argument("--output-dir", type=Path, default=Path("data/sample_movielens"))
    parser.add_argument("--num-users", type=int, default=180)
    parser.add_argument("--num-movies-per-theme", type=int, default=30)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    movies = build_movies(num_movies_per_theme=args.num_movies_per_theme)
    ratings = build_ratings(movies, num_users=args.num_users, random_state=args.random_state)

    movies[["movieId", "title", "genres"]].to_csv(args.output_dir / "movies.csv", index=False)
    ratings.to_csv(args.output_dir / "ratings.csv", index=False)

    print(f"saved to: {args.output_dir}")
    print(f"movies: {len(movies)}")
    print(f"ratings: {len(ratings)}")


if __name__ == "__main__":
    main()
