"""A tiny synthetic dataset in the exact raw formats of MovieLens 25M + the Kaggle TMDB file.

Used by the CI pipeline check: big enough for every stage to do real work (ALS has taste
groups to learn, there are replay weeks after the cutoff, overviews to embed), small
enough that the whole DVC pipeline runs in a few minutes. Deterministic (fixed seed).

    python scripts/ci/tiny_dataset.py OUT_DIR      # writes OUT_DIR/data/raw/...
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

GENRES = ["Action", "Comedy", "Drama", "Horror", "Romance", "Sci-Fi", "Animation", "Crime"]
WORDS = {
    "Action": "explosive chase mission soldier battle rescue fight escape",
    "Comedy": "hilarious misfit wedding prank awkward road trip friends",
    "Drama": "family grief courtroom struggle redemption small town secrets",
    "Horror": "haunted cabin curse demon night terror creature cellar",
    "Romance": "love letters paris summer heartbreak wedding first kiss",
    "Sci-Fi": "space robots future planet alien starship time travel",
    "Animation": "toys talking animals magic kingdom adventure friendship",
    "Crime": "heist detective gangster murder police undercover robbery",
}
TMDB_HEADER = [
    "adult", "belongs_to_collection", "budget", "genres", "homepage", "id", "imdb_id",
    "original_language", "original_title", "overview", "popularity", "poster_path",
    "production_companies", "production_countries", "release_date", "revenue", "runtime",
    "spoken_languages", "status", "tagline", "title", "video", "vote_average", "vote_count",
]  # fmt: skip


def _ts(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def _write(path: Path, header: list[str], rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def make(out: Path, n_users: int = 400, n_movies: int = 150, seed: int = 7) -> dict:
    """Write a small synthetic MovieLens + TMDB dataset in the real file formats into `out`."""
    rng = np.random.default_rng(seed)
    movies, links, tmdb, movie_genres = [], [], [], {}
    for m in range(1, n_movies + 1):
        g = list(rng.choice(GENRES, size=int(rng.integers(1, 3)), replace=False))
        year = int(rng.integers(1975, 2016))
        title = f"Movie {m}, The ({year})" if m % 17 == 0 else f"Movie {m} ({year})"
        movies.append((m, title, "|".join(g)))
        movie_genres[m] = g
        links.append((m, f"{1000000 + m:07d}", str(20000 + m)))
        words = " ".join(rng.choice(" ".join(WORDS[x] for x in g).split(), size=12))
        row = dict.fromkeys(TMDB_HEADER, "")
        row.update(id=str(20000 + m), title=f"Movie {m}", original_language="en",
                   overview=f"A story about {words}.", poster_path=f"/p{m}.jpg",
                   release_date=f"{year}-06-15", popularity=f"{rng.uniform(1, 30):.2f}",
                   vote_count=str(int(rng.integers(10, 900))), vote_average="6.5",
                   runtime="100.0", genres=str([{"id": 1, "name": x} for x in g]))  # fmt: skip
        tmdb.append([row[c] for c in TMDB_HEADER])

    start, end = _ts("2016-01-01"), _ts("2019-03-31")
    ratings = []
    for u in range(1, n_users + 1):
        taste = set(rng.choice(GENRES, size=2, replace=False))
        n_seen = min(int(rng.integers(25, 50)), n_movies)
        seen = rng.choice(np.arange(1, n_movies + 1), size=n_seen, replace=False)
        for m in seen:
            likes = bool(taste & set(movie_genres[int(m)]))
            stars = rng.choice([4.0, 4.5, 5.0]) if likes else rng.choice([1.0, 2.0, 2.5, 3.0])
            ratings.append((u, int(m), float(stars), int(rng.integers(start, end))))

    ml = out / "data" / "raw" / "ml-25m"
    _write(ml / "ratings.csv", ["userId", "movieId", "rating", "timestamp"], ratings)
    _write(ml / "movies.csv", ["movieId", "title", "genres"], movies)
    _write(ml / "links.csv", ["movieId", "imdbId", "tmdbId"], links)
    _write(out / "data" / "raw" / "tmdb" / "movies_metadata.csv", TMDB_HEADER, tmdb)
    return {"users": n_users, "movies": n_movies, "ratings": len(ratings)}


if __name__ == "__main__":
    print(make(Path(sys.argv[1] if len(sys.argv) > 1 else "ci-data")))
