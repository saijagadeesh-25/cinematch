"""Take the user-manual screenshots from the running app (docs/images/*.png).

It drives a headless browser through what a new user does: open the app, create a
profile, rate movies, look at recommendations, search on Discover, open "More like this",
check My ratings, sign out. So the manual always shows the real app.

It creates one profile (default name "Demo") with five ratings in the app database.

    pip install playwright && playwright install chromium     # once
    python scripts/take_screenshots.py                        # app at http://localhost:8501
    python scripts/take_screenshots.py --url http://localhost:8501 --pin 2468
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from playwright.sync_api import Page, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeout

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
TIMEOUT = 60_000  # ms; the first recommendation or search can take a few seconds


def settle(page: Page) -> None:
    """Wait until Streamlit has finished rerunning the script and loading images."""
    page.wait_for_timeout(600)
    page.locator('[data-testid="stStatusWidget"]').wait_for(state="hidden", timeout=TIMEOUT)
    try:  # posters come from the TMDB image server; don't wait forever without internet
        page.wait_for_function("Array.from(document.images).every(i => i.complete)",
                               timeout=15_000)  # fmt: skip
    except PlaywrightTimeout:
        pass
    page.wait_for_timeout(800)


def shot(page: Page, name: str, full: bool = False) -> None:
    settle(page)
    path = OUT / f"{name}.png"
    page.screenshot(path=str(path), full_page=full)
    print("saved", path.relative_to(OUT.parents[1]))


def go(page: Page, label: str, header: str) -> None:
    """Click a page in the sidebar menu and wait for that page's header."""
    page.keyboard.press("Escape")  # close an open rating popover first
    page.locator('[data-testid="stSidebar"]').get_by_text(label, exact=True).click()
    page.get_by_role("heading", name=header).wait_for()
    settle(page)
    top(page)


def top(page: Page) -> None:
    page.locator('[data-testid="stMain"]').evaluate("el => el.scrollTo(0, 0)")
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(300)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--name", default="Demo")
    ap.add_argument("--pin", default="2468")
    ap.add_argument("--query", default="a heist that goes wrong")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page.set_default_timeout(TIMEOUT)
        page.goto(args.url)
        page.get_by_text("Welcome to CineMatch").wait_for()
        # hide Streamlit's own toolbar (Deploy / menu) - not part of CineMatch
        page.add_style_tag(content='[data-testid="stToolbar"]{display:none !important}')
        shot(page, "01_welcome")

        # create a profile
        sidebar = page.locator('[data-testid="stSidebar"]')
        sidebar.get_by_role("tab", name="New").click()
        sidebar.get_by_label("Your name").fill(args.name)
        sidebar.get_by_label("Choose a PIN (4-12 digits)").fill(args.pin)
        sidebar.get_by_label("Repeat PIN").fill(args.pin)
        shot(page, "02_new_profile")
        sidebar.get_by_role("button", name="Create profile").click()
        page.get_by_text("Your profile number is").wait_for()
        shot(page, "03_profile_created")

        # rate five popular movies
        go(page, "⭐ Rate movies", "Rate movies")
        page.get_by_text("Popular movies to start with").wait_for()
        for i in range(5):
            page.get_by_role("button", name="☆ Rate").first.click()
            slider = page.get_by_role("slider").last
            slider.wait_for()
            if i % 2:  # vary the stars a little: 4 or 4.5
                slider.focus()
                page.keyboard.press("ArrowRight")
            if i == 0:
                shot(page, "04_rate_movie")
            page.get_by_role("button", name="Save rating").click()
            settle(page)
        page.keyboard.press("Escape")
        top(page)
        shot(page, "05_rated")

        # recommendations
        go(page, "🎯 Recommendations", "Recommended for you")
        page.locator('[data-testid="stAlert"]').first.wait_for()
        shot(page, "06_recommendations")

        # discover
        go(page, "🔎 Discover", "Discover movies")
        page.get_by_label("What are you in the mood for?").fill(args.query)
        page.keyboard.press("Enter")
        page.get_by_text(re.compile(r"results in \d+ ms")).wait_for()
        shot(page, "07_discover")
        page.get_by_role("button", name="More like this").first.click()
        page.get_by_role("heading", name=re.compile(r"^Movies like ")).wait_for()
        top(page)
        shot(page, "08_more_like_this")

        # my ratings and taste summary
        go(page, "📋 My ratings", "My ratings")
        page.get_by_role("button", name="Remove").first.wait_for()
        shot(page, "09_my_ratings")

        # sign out, then the sign-in form
        sidebar.get_by_role("button", name="Sign out").click()
        settle(page)
        sidebar.get_by_role("tab", name="Sign in").click()
        shot(page, "10_sign_in")

        browser.close()
    print(f"done - profile '{args.name}' was created for the screenshots")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
