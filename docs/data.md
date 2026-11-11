# CineMatch - Data: Sources, Formats and Known Biases

This page documents where the data comes from, what it looks like, and what biases it carries
into the model. The numbers from the exploratory analysis (distributions, long tail, missing
values, outliers, plots) are in [eda.md](eda.md), which the `eda` pipeline stage regenerates.

## 1. Business problem and success metrics

**Problem.** A movie catalogue of 62,000 titles is too big to browse. Users need a short list of
movies they are likely to enjoy, and a way to find a film when they can describe it but don't
know its title.

**What success means, and how it is measured:**

| Outcome | Metric | Target | Where it is measured |
|---|---|---|---|
| Recommendations people actually like | NDCG@10 and hit-rate@10 on held-out weeks | better than the popularity baseline | `train_eval` stage, gate check `beats_popularity` |
| Quality holds up after release | online hit-rate@10 of returning users, per replayed week | at least 0.06, else retrain | weekly replay, alert `OnlineHitRateLow` |
| A new model never makes things worse | paired hit-rate difference, champion vs challenger | 95 % CI lower bound >= -0.02 | canary |
| Fast enough to feel instant | p95 latency of a recommendation | < 200 ms in the model; at most champion + 50 ms in the canary; alert above 500 ms end to end | sanity gate, canary, `SlowRecommendations` alert |
| Search finds the right film | self-retrieval@1 of movie descriptions | >= 70 % | `embed_movies` stage |
| Always available | share of 5xx responses | alert above 5 % | `HighErrorRate` alert |

## 2. Sources

| Dataset | Origin | Licence / use | What we use from it |
|---|---|---|---|
| **MovieLens 25M** | GroupLens Research, University of Minnesota (grouplens.org/datasets/movielens/25m) | research use, no redistribution | `ratings.csv`, `movies.csv`, `links.csv` |
| **The Movies Dataset** | Kaggle (Rounak Banik), built from TMDB | CC0 | `movies_metadata.csv`: plot overview, poster path, language, release date |

Both are downloaded once into `data/raw/` and versioned with DVC (local DVC remote; the
`ingest` stage depends on them, so a changed file reruns the pipeline). Nothing is fetched at run time; the pipeline never calls an external API.

## 3. Formats

| File | Rows | Columns used | Format notes |
|---|---|---|---|
| ratings.csv | 25,000,095 | userId, movieId, rating, timestamp | ratings 0.5-5.0 in half stars; Unix seconds (UTC) |
| movies.csv | 62,423 | movieId, title, genres | year inside the title "(1999)"; genres joined by "\|" |
| links.csv | 62,423 | movieId, imdbId, tmdbId | imdbId has leading zeros (kept as text) |
| movies_metadata.csv | 45,466 | id, overview, poster_path, original_language, release_date, popularity, vote_average, vote_count, runtime | overviews contain commas, quotes and newlines; a few rows have dates in the `id` column |

After `transform`: 62,316 movies have a TMDB match and 41,992 have a plot overview. The
ratings are split at 2019-01-01 into a training history (23,799,461 ratings, 156,843 users,
52,057 movies) and 47 weekly replay batches (1,200,634 ratings, 10,601 users, of whom 5,698 are
new, and 6,990 movies not seen in training). Schemas of every file the pipeline writes are in
the [LLD](lld.md), section 3.

## 4. Known biases and how the project deals with them

| Bias | Why it exists | Effect | What the project does |
|---|---|---|---|
| **Popularity bias** | A few films get most of the ratings: the top 1 % of movies get 48 % of all ratings, the top 10 % get 94 % (Gini 0.94); 69 % of movies have fewer than 20 ratings | Models drift towards blockbusters; niche films are rarely recommended | Popularity baseline as the bar to beat; coverage and a popularity-bias metric reported next to NDCG; the re-ranker adds plot similarity, which does not depend on rating counts |
| **Selection bias** | People rate what they chose to watch: half of all ratings (49.8 %) are 4 or more, mean 3.53 | Ratings lean positive; a missing rating is not a dislike | Implicit ALS: ratings above 3 are "liked", below are a confident "no"; unrated movies are unknown, not negative |
| **Activity bias** | Ratings per user range from 20 to 32,202 (median 71); the 163 most active users (top 0.1 %) made 2.6 % of all ratings | Heavy users could dominate training and metrics | Metrics are averaged per user, so every user counts once; heavy users are kept because they are real |
| **Survivorship in MovieLens** | MovieLens only includes users with at least 20 ratings | No truly cold users in the data | New-user handling (fold-in from a few ratings, popularity with no ratings) is tested separately, and the replay's new users are measured as their own segment |
| **Time** | Ratings span 1995-2019; tastes and the catalogue change | A random split would leak the future | Time-based split, weekly replay, drift monitoring and retraining |
| **Catalogue / language** | TMDB metadata is mostly English-language; 20,431 movies (a third) have no overview and 5,062 have no genres | Search and the re-ranker know less about those films | Movies without an overview are embedded from title and genres; the UI shows a tile when there is no poster |
| **Demographics** | MovieLens users are self-selected volunteers of a US research site; no demographic data | Results may not transfer to other audiences | Stated as a limitation ([HLD](hld.md), section 9); no demographic features are used |

## 5. Data quality checks

| Where | Checks | On failure |
|---|---|---|
| `validate` stage (Great Expectations) | rating in the half-star set, ids not null, no duplicate (user, movie), every rated movie exists, timestamps after 1995, TMDB ids and overviews mostly valid | critical: the pipeline stops |
| every replay week | not empty, no nulls, ratings in the half-star set, no duplicate (user, movie), every movie known (critical); timestamps inside the week (warning). New-user and new-movie shares are measured for drift | critical: the week is rejected, alert `ReplayBatchRejected` |
| `feature_store` stage | online features equal offline features for 500 users and 500 movies | the stage fails |
| `eda` stage | missing values, duplicates, outliers, distribution shift, reported in [eda.md](eda.md) | report only |
