"""The app's own data: user profiles and ratings made in the web UI (SQLite).

App profiles get ids from 10_000_000 upwards so they can never clash with MovieLens
userIds. MovieLens users can also rate in the app; those ratings are stored here and
merged with their training history when recommending.

Sign-in: every app profile has a PIN, stored only as a salted PBKDF2-SHA256 hash.
Signing in creates a session token (random, 256 bit); only its SHA-256 is stored, so a
copy of the database can't be used to sign in. 5 wrong PINs lock a profile for 5 min.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

APP_USER_ID_START = 10_000_000
PBKDF2_ROUNDS = 200_000
SESSION_DAYS = 30
MAX_FAILED_LOGINS = 5
LOCK_MINUTES = 5

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash  TEXT PRIMARY KEY,
    user_id     INTEGER NOT NULL,
    created_at  TEXT NOT NULL,
    expires_at  TEXT NOT NULL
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
    """The app's own SQLite database: profiles, PIN hashes, sessions and ratings."""

    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        with self._conn() as conn:
            conn.executescript(SCHEMA)
            # columns added after the first release (profiles created before have no PIN)
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(users)")}
            for col, ddl in (("pin_hash", "TEXT"), ("failed_logins", "INTEGER NOT NULL DEFAULT 0"),
                             ("locked_until", "TEXT")):  # fmt: skip
                if col not in cols:
                    conn.execute(f"ALTER TABLE users ADD COLUMN {col} {ddl}")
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
        """App profile ids start at 10,000,000; lower ids are MovieLens users."""
        return user_id >= APP_USER_ID_START

    def create_user(self, name: str, pin: str) -> dict:
        """Create a profile with a hashed PIN and return it."""
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            cur = conn.execute("INSERT INTO users(name, created_at, pin_hash) VALUES (?, ?, ?)",
                               (name, now, hash_pin(pin)))  # fmt: skip
            return {"user_id": cur.lastrowid, "name": name, "created_at": now}

    def check_pin(self, user_id: int, pin: str) -> str:
        """'ok' | 'unknown' | 'locked' | 'wrong' | 'pin_set' (first PIN for an old profile)."""
        now = datetime.now(timezone.utc)
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            if row is None:
                return "unknown"
            if row["locked_until"] and datetime.fromisoformat(row["locked_until"]) > now:
                return "locked"
            if row["pin_hash"] is None:  # profile from before PINs existed: claim it
                conn.execute("UPDATE users SET pin_hash = ?, failed_logins = 0 WHERE user_id = ?",
                             (hash_pin(pin), user_id))  # fmt: skip
                return "pin_set"
            if verify_pin(pin, row["pin_hash"]):
                conn.execute("UPDATE users SET failed_logins = 0, locked_until = NULL "
                             "WHERE user_id = ?", (user_id,))  # fmt: skip
                return "ok"
            failed = row["failed_logins"] + 1
            locked = (now + timedelta(minutes=LOCK_MINUTES)).isoformat() \
                if failed >= MAX_FAILED_LOGINS else None
            conn.execute("UPDATE users SET failed_logins = ?, locked_until = ? WHERE user_id = ?",
                         (0 if locked else failed, locked, user_id))  # fmt: skip
            return "locked" if locked else "wrong"

    def create_session(self, user_id: int) -> tuple[str, str]:
        """Start a 30-day session; returns (token, expiry). Only the token's SHA-256 is stored."""
        token = secrets.token_urlsafe(32)
        now = datetime.now(timezone.utc)
        expires = (now + timedelta(days=SESSION_DAYS)).isoformat()
        with self._conn() as conn:
            conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now.isoformat(),))
            conn.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)",
                         (_sha256(token), user_id, now.isoformat(), expires))  # fmt: skip
        return token, expires

    def session_user(self, token: str) -> int | None:
        """The profile a token belongs to, or None if unknown or expired."""
        with self._conn() as conn:
            row = conn.execute("SELECT user_id, expires_at FROM sessions WHERE token_hash = ?",
                               (_sha256(token),)).fetchone()  # fmt: skip
        if row is None or datetime.fromisoformat(row["expires_at"]) < datetime.now(timezone.utc):
            return None
        return int(row["user_id"])

    def delete_session(self, token: str) -> None:
        """Sign out: forget the token."""
        with self._conn() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_sha256(token),))

    def get_user(self, user_id: int) -> dict | None:
        """One profile as a dict, or None."""
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            return dict(row) if row else None

    def count_users(self) -> int:
        """Number of app profiles (exported as a metric)."""
        with self._conn() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    def upsert_rating(self, user_id: int, movie_id: int, rating: float) -> None:
        """Save a rating, replacing an earlier rating of the same movie."""
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO ratings(user_id, movie_id, rating, rated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(user_id, movie_id) DO UPDATE SET rating=excluded.rating, "
                "rated_at=excluded.rated_at",
                (user_id, movie_id, rating, now),
            )

    def delete_rating(self, user_id: int, movie_id: int) -> bool:
        """Remove a rating; False if there was none."""
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM ratings WHERE user_id = ? AND movie_id = ?", (user_id, movie_id)
            )
            return cur.rowcount > 0

    def ratings(self, user_id: int) -> list[dict]:
        """All ratings of a profile, newest first."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT movie_id, rating, rated_at FROM ratings WHERE user_id = ? "
                "ORDER BY rated_at DESC",
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def ping(self) -> bool:
        """True when the database answers a query."""
        try:
            with self._conn() as conn:
                conn.execute("SELECT 1")
            return True
        except sqlite3.Error:
            return False


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def hash_pin(pin: str) -> str:
    """PBKDF2-SHA256 hash of a PIN with a random salt, stored as one string."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", pin.encode(), salt, PBKDF2_ROUNDS)
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${salt.hex()}${digest.hex()}"


def verify_pin(pin: str, stored: str) -> bool:
    """Check a PIN against a stored hash in constant time."""
    try:
        _, rounds, salt, digest = stored.split("$")
        check = hashlib.pbkdf2_hmac("sha256", pin.encode(), bytes.fromhex(salt), int(rounds))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(check.hex(), digest)  # constant time
