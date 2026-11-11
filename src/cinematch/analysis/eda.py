"""DVC stage eda - exploratory data analysis of the ratings and the movie catalogue.

Reads the cleaned outputs of `transform` (training ratings, replay weeks, movies) and the
raw TMDB table, and writes

  reports/eda_metrics.json   every number below (DVC metrics, shown in the console)
  docs/eda.md                the same numbers as a readable report, regenerated each run
  docs/images/eda/*.png      the plots used by docs/eda.md

What it looks at: size and sparsity, the rating scale, how active users are, how
concentrated ratings are on few movies (long tail), activity over time, genres, missing
metadata, outliers, and how the replay period (2019) differs from training - the
distribution shift the weekly drift monitor is there to catch.

It changes no data and no model, so nothing else in the pipeline depends on it.

Run:  python -m cinematch.analysis.eda --params params.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cinematch.features.build import load_ratings
from cinematch.utils.config import load_params, resolve_path, write_json
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.eda")
RATING_VALUES = [x / 2 for x in range(1, 11)]  # 0.5 .. 5.0
HALF_STARS = [0.5, 1.5, 2.5, 3.5, 4.5]
POWER_USER_QUANTILE = 0.999  # "outlier" raters: above this share of users by activity


def settings(params: dict[str, Any]) -> dict[str, Any]:
    """The eda: section of params.yaml with defaults (report path, image folder, ALS minimum)."""
    cfg = params.get("eda") or {}
    return {"report": cfg.get("report", "docs/eda.md"),
            "images": cfg.get("images", "docs/images/eda"),
            "min_item_ratings": int((params.get("als") or {}).get("min_item_ratings", 20))}


# ------------------------------------------------------------------ numbers
def _quantiles(counts: np.ndarray) -> dict[str, float]:
    q = np.percentile(counts, [50, 90, 99]) if len(counts) else [0, 0, 0]
    lo, hi = (int(counts.min()), int(counts.max())) if len(counts) else (0, 0)
    return {"min": lo, "median": float(q[0]), "p90": float(q[1]), "p99": float(q[2]), "max": hi,
            "mean": round(float(counts.mean()), 1) if len(counts) else 0.0}  # fmt: skip


def gini(counts: np.ndarray) -> float:
    """0 = every movie rated equally often, 1 = all ratings on one movie."""
    x = np.sort(counts.astype(np.float64))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def top_share(counts: np.ndarray, share: float) -> float:
    """Share of all ratings that go to the top `share` of movies."""
    x = np.sort(counts)[::-1]
    n = max(1, int(round(len(x) * share)))
    return float(x[:n].sum() / x.sum()) if x.sum() else 0.0


def duplicate_pairs(ratings: pd.DataFrame) -> int:
    """Ratings that repeat a (user, movie) pair - via one int64 key, cheaper than pandas."""
    key = ratings["userId"].to_numpy(np.int64) * 10_000_000 + ratings["movieId"].to_numpy(np.int64)
    return int(len(key) - len(np.unique(key)))


def genre_shares(ratings: pd.DataFrame, genres: dict[int, list[str]]) -> dict[str, float]:
    """Share of ratings per genre (a movie with 3 genres counts for each)."""
    per_movie = ratings["movieId"].value_counts()
    total: dict[str, float] = {}
    for movie, n in per_movie.items():
        for g in genres.get(int(movie), []):
            total[g] = total.get(g, 0) + int(n)
    s = sum(total.values()) or 1
    return {g: round(v / s, 4) for g, v in sorted(total.items(), key=lambda kv: -kv[1])}


def analyse(train: pd.DataFrame, replay: pd.DataFrame, movies: pd.DataFrame,
            tmdb: pd.DataFrame | None, min_item_ratings: int) -> dict[str, Any]:  # fmt: skip
    """All EDA numbers. `train`/`replay` need userId, movieId, rating, timestamp."""
    allr = pd.concat([train, replay], ignore_index=True)
    n, users = len(allr), allr["userId"].nunique()
    rated_movies = allr["movieId"].nunique()
    per_user = allr.groupby("userId").size().to_numpy()
    per_movie = allr.groupby("movieId").size().to_numpy()
    values, counts = np.unique(allr["rating"].to_numpy(), return_counts=True)
    dist = {f"{v:.1f}": 0 for v in RATING_VALUES}
    dist.update({f"{float(v):.1f}": int(c) for v, c in zip(values, counts)})
    years = pd.to_datetime(allr["timestamp"], unit="s", utc=True).dt.year
    by_year = years.value_counts().sort_index()
    genres = {int(m): [str(g) for g in (gs if gs is not None else [])]
              for m, gs in zip(movies["movieId"], movies["genres"])}  # fmt: skip
    cut = int(np.percentile(per_user, POWER_USER_QUANTILE * 100))
    power = per_user > cut
    train_gen, replay_gen = genre_shares(train, genres), genre_shares(replay, genres)
    genre_shift = {g: round(replay_gen.get(g, 0.0) - train_gen.get(g, 0.0), 4)
                   for g in set(train_gen) | set(replay_gen)}  # fmt: skip
    new_users = set(replay["userId"].unique()) - set(train["userId"].unique())
    new_movies = set(replay["movieId"].unique()) - set(train["movieId"].unique())
    no_genre = sum(1 for g in genres.values() if not g or g == ["(no genres listed)"])
    out: dict[str, Any] = {
        "ratings": int(n), "users": int(users), "movies_in_catalogue": int(len(movies)),
        "movies_rated": int(rated_movies),
        "density": round(n / (users * rated_movies), 6) if users and rated_movies else 0.0,
        "first_rating": datetime.fromtimestamp(int(allr["timestamp"].min()), timezone.utc)
        .strftime("%Y-%m-%d"),
        "last_rating": datetime.fromtimestamp(int(allr["timestamp"].max()), timezone.utc)
        .strftime("%Y-%m-%d"),
        "rating_mean": round(float(allr["rating"].mean()), 3),
        "rating_median": float(allr["rating"].median()),
        "rating_distribution": dist,
        "share_half_star": round(float(np.isin(allr["rating"], HALF_STARS).mean()), 4),
        "share_liked": round(float((allr["rating"] >= 4.0).mean()), 4),
        "ratings_per_user": _quantiles(per_user),
        "ratings_per_movie": _quantiles(per_movie),
        "min_item_ratings": int(min_item_ratings),
        "movies_below_min_ratings": int((per_movie < min_item_ratings).sum()),
        "share_movies_below_min_ratings": round(float((per_movie < min_item_ratings).mean()), 4),
        "top_1pct_movies_share_of_ratings": round(top_share(per_movie, 0.01), 4),
        "top_10pct_movies_share_of_ratings": round(top_share(per_movie, 0.10), 4),
        "gini_movie_popularity": round(gini(per_movie), 4),
        "ratings_per_year": {str(int(y)): int(c) for y, c in by_year.items()},
        "power_user_threshold": cut,
        "power_users": int(power.sum()),
        "power_users_share_of_ratings": round(float(per_user[power].sum() / n), 4) if n else 0.0,
        "genre_share_train": train_gen,
        "genre_share_replay": replay_gen,
        "genre_shift_replay_minus_train": dict(sorted(genre_shift.items(),
                                                      key=lambda kv: -abs(kv[1]))),
        "mean_rating_train": round(float(train["rating"].mean()), 3),
        "mean_rating_replay": round(float(replay["rating"].mean()), 3) if len(replay) else None,
        "replay_new_users_share": round(len(new_users) / max(1, replay["userId"].nunique()), 4),
        "replay_new_movies": int(len(new_movies)),
        "missing": {
            "movies_without_year": int(movies["year"].isna().sum()),
            "movies_without_genres": int(no_genre),
            "movies_without_tmdb_match": int(movies["tmdbId"].isna().sum()),
            "movies_without_overview": int((~movies["has_overview"].astype(bool)).sum()),
            "ratings_with_missing_values": int(allr[["userId", "movieId", "rating",
                                                     "timestamp"]].isna().any(axis=1).sum()),
            "duplicate_user_movie_pairs": duplicate_pairs(allr),
        },
    }  # fmt: skip
    if tmdb is not None:
        out["missing"]["tmdb_rows"] = int(len(tmdb))
        out["missing"]["tmdb_rows_with_bad_id"] = int(
            pd.to_numeric(tmdb["id"], errors="coerce").isna().sum())
    return out


# ------------------------------------------------------------------ plots
def plots(m: dict[str, Any], per_user: np.ndarray, per_movie: np.ndarray,
          out_dir: Path) -> list[str]:  # fmt: skip
    """Draw the five EDA plots into `out_dir`; returns their names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    blue, grey = "#2f6fb2", "#8a8f98"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 110})  # fmt: skip
    made = []

    def save(fig, name: str) -> None:
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}.png")
        plt.close(fig)
        made.append(name)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    dist = m["rating_distribution"]
    vals = [dist[k] / 1e6 for k in dist]
    ax.bar(list(dist), vals, color=[blue if float(k) >= 4 else grey for k in dist])
    ax.set_xlabel("rating (stars)")
    ax.set_ylabel("ratings (millions)")
    ax.set_title(f"Rating distribution - mean {m['rating_mean']}, "
                 f"{m['share_liked']:.0%} are 4 or more (blue = 'liked')")  # fmt: skip
    save(fig, "rating_distribution")

    fig, ax = plt.subplots(figsize=(7, 3.4))
    years = m["ratings_per_year"]
    ax.bar(list(years), [v / 1e6 for v in years.values()], color=blue)
    ax.set_ylabel("ratings (millions)")
    ax.set_title("Ratings per year")
    ax.tick_params(axis="x", rotation=90)
    save(fig, "ratings_per_year")

    fig, ax = plt.subplots(figsize=(7, 3.4))
    bins = np.logspace(np.log10(max(1, per_user.min())), np.log10(per_user.max() + 1), 50)
    ax.hist(per_user, bins=bins, color=blue)
    ax.set_xscale("log")
    ax.set_xlabel("ratings per user (log scale)")
    ax.set_ylabel("users")
    ax.axvline(m["ratings_per_user"]["median"], color="black", linestyle="--", linewidth=1)
    ax.set_title(f"User activity - median {m['ratings_per_user']['median']:.0f} ratings, "
                 f"max {m['ratings_per_user']['max']:,}")  # fmt: skip
    save(fig, "user_activity")

    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.sort(per_movie)[::-1]
    ax.plot(np.arange(1, len(x) + 1), x, color=blue)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("movie rank by number of ratings (log)")
    ax.set_ylabel("ratings (log)")
    ax.set_title(f"Long tail - top 1% of movies get {m['top_1pct_movies_share_of_ratings']:.0%} "
                 f"of ratings, Gini {m['gini_movie_popularity']:.2f}")  # fmt: skip
    save(fig, "movie_long_tail")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    tr, rp = m["genre_share_train"], m["genre_share_replay"]
    names = list(tr)[:15][::-1]
    y = np.arange(len(names))
    ax.barh(y + 0.2, [tr.get(g, 0) for g in names], height=0.4, color=grey, label="training")
    ax.barh(y - 0.2, [rp.get(g, 0) for g in names], height=0.4, color=blue, label="replay (2019)")
    ax.set_yticks(y, names)
    ax.set_xlabel("share of ratings")
    ax.set_title("Genres: training vs replay period (what drift monitoring compares)")
    ax.legend(frameon=False)
    save(fig, "genre_shift")
    return made


# ------------------------------------------------------------------ report
def _pct(x: float) -> str:
    return f"{x:.1%}"


def report_md(m: dict[str, Any], images_rel: str, generated: str) -> str:
    """docs/eda.md: numbers + plots + what they mean for the design."""
    ru, rm, miss = m["ratings_per_user"], m["ratings_per_movie"], m["missing"]
    shift = list(m["genre_shift_replay_minus_train"].items())[:3]
    shift_txt = ", ".join(f"{g} {d:+.1%}" for g, d in shift)
    sparsity = (f"Only {m['density']:.2%} of all user-movie pairs have a rating. "
                "That sparsity is why the model is matrix factorisation (ALS), which shares "
                "information across users, and not a separate model per user.")
    tmdb_row = (f"| TMDB rows with a malformed id | {miss['tmdb_rows_with_bad_id']:,} |"
                if "tmdb_rows_with_bad_id" in miss else "")
    lean = ("People mostly rate what they chose to watch, so the scale leans positive. "
            if m["rating_mean"] > 3.0 else "")
    skew = ("Activity is very skewed. " if ru["median"] and ru["p99"] / ru["median"] > 5 else "")
    min_note = (f"Every user has at least {ru['min']} ratings (MovieLens only includes users with "
                "20 or more). " if ru["min"] >= 20 else "")
    img = images_rel.rstrip("/")
    return f"""# CineMatch - Exploratory Data Analysis

Generated by the `eda` pipeline stage on {generated} (`dvc repro eda`); do not edit by hand.
Data: MovieLens 25M ratings (training period + the 2019 replay weeks) and the TMDB catalogue.
Sources, formats and known biases are described in [data.md](data.md).

## 1. Size and sparsity

| Item | Value |
|---|---|
| Ratings | {m['ratings']:,} |
| Users | {m['users']:,} |
| Movies in the catalogue | {m['movies_in_catalogue']:,} |
| Movies rated at least once | {m['movies_rated']:,} |
| Period | {m['first_rating']} to {m['last_rating']} |
| Density (ratings / users x rated movies) | {m['density']:.4%} |

{sparsity}

## 2. Ratings

![Rating distribution]({img}/rating_distribution.png)

Mean {m['rating_mean']}, median {m['rating_median']}. {_pct(m['share_liked'])} of ratings are 4 or
more, the threshold used for "liked" everywhere in the project. Half-star ratings are
{_pct(m['share_half_star'])} of all ratings. {lean}Low ratings carry a strong "no" signal, which
is why implicit ALS gives them high confidence (confidence = 1 + alpha x |rating - 3|) instead
of ignoring them.

## 3. Users

![User activity]({img}/user_activity.png)

| Ratings per user | min | median | p90 | p99 | max |
|---|---|---|---|---|---|
| | {ru['min']} | {ru['median']:.0f} | {ru['p90']:.0f} | {ru['p99']:.0f} | {ru['max']:,} |

{min_note}{skew}The {m['power_users']:,} most active users (above
{m['power_user_threshold']:,} ratings, the top 0.1 %) made {_pct(m['power_users_share_of_ratings'])}
of all ratings. They are kept (they are real users), but evaluation counts every user once, so
they cannot dominate the metrics.

## 4. Movies and the long tail

![Long tail]({img}/movie_long_tail.png)

| Ratings per movie | min | median | p90 | p99 | max |
|---|---|---|---|---|---|
| | {rm['min']} | {rm['median']:.0f} | {rm['p90']:.0f} | {rm['p99']:.0f} | {rm['max']:,} |

The top 1 % of movies get {_pct(m['top_1pct_movies_share_of_ratings'])} of all ratings and the top
10 % get {_pct(m['top_10pct_movies_share_of_ratings'])} (Gini {m['gini_movie_popularity']:.2f}).
{m['movies_below_min_ratings']:,} movies ({_pct(m['share_movies_below_min_ratings'])}) have
fewer than the {m['min_item_ratings']} ratings ALS needs to learn a reliable vector, so ALS
does not recommend them (`als.min_item_ratings`). This popularity concentration is also why
the project reports coverage and a popularity-bias metric next to NDCG, and why the re-ranker
uses description similarity, which works for less-rated movies too.

## 5. Activity over time

![Ratings per year]({img}/ratings_per_year.png)

Ratings are not spread evenly over the years, so a random train/test split would mix old and
new behaviour. The project splits by time (training before 2019-01-01, replay after) and
evaluates on the most recent weeks.

## 6. Training vs replay period (distribution shift)

![Genre shift]({img}/genre_shift.png)

Mean rating {m['mean_rating_train']} in training vs {m['mean_rating_replay']} in the replay
period. Largest changes in genre share: {shift_txt}.
{_pct(m['replay_new_users_share'])} of the users active in the replay period are new (no
training ratings), and {m['replay_new_movies']:,} movies appear only in the replay period.
These are exactly the effects the weekly drift monitor (PSI of rating and genre distributions),
the fold-in for new users and the retraining triggers exist for.

## 7. Missing values, duplicates and outliers

| Check | Count |
|---|---|
| Ratings with a missing field | {miss['ratings_with_missing_values']:,} |
| Duplicate (user, movie) ratings | {miss['duplicate_user_movie_pairs']:,} |
| Movies without a year in the title | {miss['movies_without_year']:,} |
| Movies without genres | {miss['movies_without_genres']:,} |
| Movies without a TMDB match | {miss['movies_without_tmdb_match']:,} |
| Movies without a plot overview | {miss['movies_without_overview']:,} |
{tmdb_row}

How each is handled: rating fields, ranges and duplicates are checked by the `validate` stage
(critical: the pipeline stops). Movies without a year or genres keep empty values. Malformed
TMDB ids are dropped in `transform`. Movies without an overview are embedded from title and
genres only, and the UI shows a coloured tile when there is no poster. Very active users are
real users and are kept (section 3).
"""


# ------------------------------------------------------------------ stage
def run(params: dict[str, Any]) -> dict[str, Any]:
    """Run the whole analysis: read the data, compute the numbers, draw the plots, write the
    report and metrics.
    """
    started = time.perf_counter()
    cfg = settings(params)
    processed = resolve_path(params["paths"]["processed_dir"])
    replay_dir = resolve_path(params["paths"]["replay_dir"])
    train = load_ratings([processed / "train_ratings.parquet"])
    replay = load_ratings([replay_dir]) if any(replay_dir.glob("**/*.parquet")) else \
        train.iloc[:0].copy()  # fmt: skip
    movies = pd.read_parquet(processed / "movies.parquet",
                             columns=["movieId", "year", "genres", "tmdbId", "has_overview"])
    tmdb_path = resolve_path(params["paths"]["interim_dir"]) / "tmdb"
    tmdb = pd.read_parquet(tmdb_path, columns=["id"]) if tmdb_path.exists() else None
    metrics = analyse(train, replay, movies, tmdb, cfg["min_item_ratings"])
    allr = pd.concat([train[["userId", "movieId"]], replay[["userId", "movieId"]]])
    per_user = allr.groupby("userId").size().to_numpy()
    per_movie = allr.groupby("movieId").size().to_numpy()
    del train, replay, allr
    images = resolve_path(cfg["images"])
    report = resolve_path(cfg["report"])
    metrics["plots"] = plots(metrics, per_user, per_movie, images)
    images_rel = os.path.relpath(images, report.parent)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(report_md(metrics, images_rel,
                                datetime.now(timezone.utc).strftime("%Y-%m-%d")))  # fmt: skip
    metrics["seconds"] = round(time.perf_counter() - started, 1)
    metrics["rows_per_sec"] = round(metrics["ratings"] / metrics["seconds"], 1) \
        if metrics["seconds"] else 0.0  # fmt: skip
    write_json(resolve_path(params["paths"]["reports_dir"]) / "eda_metrics.json", metrics)
    log.info("EDA: %d ratings, %d users, %d movies in %.1fs -> %s", metrics["ratings"],
             metrics["users"], metrics["movies_rated"], metrics["seconds"], report)  # fmt: skip
    return metrics


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (used by DVC and the MLproject); returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        run(load_params(args.params))
    except Exception:  # noqa: BLE001
        log.exception("eda stage failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
