"""Small UI building blocks for the Streamlit app: theme CSS, posters, movie cards.

Posters: TMDB links from the 2017 dataset are sometimes dead. Every poster is drawn as
a coloured tile with the title on it, and the image is layered on top as a CSS
background - if the image fails to load the browser simply doesn't draw it and the
tile shows through. No JavaScript, no extra requests from the server.
"""

from __future__ import annotations

import html

import streamlit as st

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1250px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.cm-card {display: flex; gap: 14px; height: 172px; overflow: hidden;}
.cm-poster {position: relative; flex: none; width: 112px; height: 168px; border-radius: 8px;
            overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,.25);}
.cm-poster-fallback {position: absolute; inset: 0; display: flex; align-items: center;
            justify-content: center; text-align: center; padding: 8px; color: #fff;
            font-weight: 600; font-size: 0.82rem; line-height: 1.2;}
.cm-poster-img {position: absolute; inset: 0; background-size: cover;
            background-position: center;}
.cm-body {min-width: 0; display: flex; flex-direction: column; gap: 4px;}
.cm-title {font-weight: 700; font-size: 1.02rem; line-height: 1.25;
            display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
            overflow: hidden;}
.cm-rank {color: var(--primary-color, #e4572e); margin-right: 4px;}
.cm-meta {font-size: 0.8rem; opacity: 0.75;}
.cm-chips {display: flex; flex-wrap: wrap; gap: 4px;}
.cm-chip {font-size: 0.72rem; padding: 1px 8px; border-radius: 999px;
            background: rgba(128,128,128,.15);}
.cm-badge {font-size: 0.72rem; padding: 1px 8px; border-radius: 999px; font-weight: 600;
            background: rgba(228,87,46,.15); color: #c2410c;}
.cm-mine {background: rgba(22,163,74,.15); color: #15803d;}
.cm-overview {font-size: 0.86rem; line-height: 1.35; opacity: 0.9;
            display: -webkit-box; -webkit-line-clamp: 4; -webkit-box-orient: vertical;
            overflow: hidden;}
.cm-hero {padding: 18px 22px; border-radius: 12px; margin-bottom: 10px;
            background: linear-gradient(120deg, rgba(228,87,46,.14), rgba(228,87,46,.03));}
.cm-hero b {font-size: 1.05rem;}
</style>
"""


def inject_css() -> None:
    """Add the app's CSS (cards, badges, poster tiles) to the page."""
    st.markdown(CSS, unsafe_allow_html=True)


def _tile_colour(movie_id: int) -> str:
    hue = (int(movie_id) * 47) % 360
    return (f"linear-gradient(160deg, hsl({hue},45%,38%), "
            f"hsl({(hue + 40) % 360},50%,22%))")  # fmt: skip


def year_text(year) -> str:
    """" (1999)" for a valid year, "" otherwise."""
    try:
        return f" ({int(year)})" if year is not None else ""
    except (TypeError, ValueError):
        return ""


def poster_html(movie: dict) -> str:
    """The poster image, or a coloured tile with the title when there is no poster."""
    title = html.escape(movie.get("title", "")) + year_text(movie.get("year"))
    url = movie.get("poster_url") or ""
    img = ""
    if url.startswith("https://") or url.startswith("http://"):
        safe_url = html.escape(url, quote=True).replace("(", "%28").replace(")", "%29")
        img = f'<div class="cm-poster-img" style="background-image:url({safe_url})"></div>'
    return (f'<div class="cm-poster" style="background:{_tile_colour(movie["movie_id"])}">'
            f'<div class="cm-poster-fallback">{title}</div>{img}</div>')  # fmt: skip


def card_html(movie: dict, rank: int | None = None, score: float | None = None,
              my_rating: float | None = None) -> str:  # fmt: skip
    """HTML of a movie card: poster, title, genres, rating, recent activity and badges (rank, %
    match, your rating).
    """
    title = html.escape(movie.get("title", "")) + year_text(movie.get("year"))
    rank_html = f'<span class="cm-rank">#{rank}</span>' if rank else ""
    chips = "".join(f'<span class="cm-chip">{html.escape(g)}</span>'
                    for g in (movie.get("genres") or [])[:4])  # fmt: skip
    if score is not None:
        chips += f'<span class="cm-badge">{max(score, 0):.0%} match</span>'
    if my_rating is not None:
        chips += f'<span class="cm-badge cm-mine">you: {my_rating:g}★</span>'
    meta = ""
    if movie.get("avg_rating"):
        recent = movie.get("ratings_recent") or 0  # Feast online store (Phase 2)
        trend = f" · 🔥 {recent:,} in the last 4 weeks" if recent else ""
        meta = (f'<div class="cm-meta">avg {movie["avg_rating"]:.1f}★ · '
                f'{movie.get("n_ratings", 0):,} ratings{trend}</div>')  # fmt: skip
    overview = html.escape(movie.get("overview") or "No description available.")
    return (f'<div class="cm-card">{poster_html(movie)}<div class="cm-body">'
            f'<div class="cm-title">{rank_html}{title}</div>'
            f'<div class="cm-chips">{chips}</div>{meta}'
            f'<div class="cm-overview">{overview}</div></div></div>')  # fmt: skip
