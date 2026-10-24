"""The app's own data: user profiles and ratings made in the web UI (SQLite).

App profiles get ids from 10_000_000 upwards so they can never clash with MovieLens
userIds. MovieLens users can also rate in the app; those ratings are stored here and
merged with their training history when recommending.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

APP_USER_ID_START = 10_000_000

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ratings (
    user_id     INTEGER NOT NULL,
    movie_id    INTEGER NOT NULL,
    rating      REAL NOT NULL CHECK (rating >= 0.5 AND rating <= 5.0),
    rated_at    TEXT NOT NULL,
    PRIMARY KEY (user_id, movie_id)
);
"""


class AppStore:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        with self._conn() as conn:
            conn.executescript(SCHEMA)
            seq = conn.execute("SELECT seq FROM sqlite_sequence WHERE name='users'").fetchone()
            if seq is None:
                conn.execute(
                    "INSERT INTO sqlite_sequence(name, seq) VALUES ('users', ?)",
                    (APP_USER_ID_START - 1,),
                )

    @contextmanager
    def _conn(self):
        with self._lock:
            conn = sqlite3.connect(self.db_path, timeout=5)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def is_app_user(user_id: int) -> bool:
        return user_id >= APP_USER_ID_START

    def create_user(self, name: str) -> dict:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            cur = conn.execute("INSERT INTO users(name, created_at) VALUES (?, ?)", (name, now))
            return {"user_id": cur.lastrowid, "name": name, "created_at": now}

    def get_user(self, user_id: int) -> dict | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            return dict(row) if row else None

    def list_users(self, limit: int = 200) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT u.user_id, u.name, u.created_at, COUNT(r.movie_id) AS n_ratings "
                "FROM users u LEFT JOIN ratings r ON r.user_id = u.user_id "
                "GROUP BY u.user_id ORDER BY u.user_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def count_users(self) -> int:
        with self._conn() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    def upsert_rating(self, user_id: int, movie_id: int, rating: float) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO ratings(user_id, movie_id, rating, rated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(user_id, movie_id) DO UPDATE SET rating=excluded.rating, "
                "rated_at=excluded.rated_at",
                (user_id, movie_id, rating, now),
            )

    def delete_rating(self, user_id: int, movie_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM ratings WHERE user_id = ? AND movie_id = ?", (user_id, movie_id)
            )
            return cur.rowcount > 0

    def ratings(self, user_id: int) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT movie_id, rating, rated_at FROM ratings WHERE user_id = ? "
                "ORDER BY rated_at DESC",
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def ping(self) -> bool:
        try:
            with self._conn() as conn:
                conn.execute("SELECT 1")
            return True
        except sqlite3.Error:
            return False
