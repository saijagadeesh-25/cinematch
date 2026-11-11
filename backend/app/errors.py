"""Application errors and the single JSON error format every endpoint returns:

{"error": {"code": "...", "message": "...", "request_id": "..."}}
"""

from __future__ import annotations


class AppError(Exception):
    """Base of all expected errors; turned into {"error": {code, message, request_id}} with its
    status.
    """
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class NotFoundError(AppError):
    """Unknown user or movie (404)."""
    status_code = 404
    code = "not_found"


class AuthRequiredError(AppError):
    """No valid session token for an app profile (or wrong profile number / PIN)."""

    status_code = 401
    code = "auth_required"


class ForbiddenError(AppError):
    """Signed in, but as a different profile."""

    status_code = 403
    code = "forbidden"


class TooManyAttemptsError(AppError):
    """Too many wrong PINs: the profile is locked for a while (429)."""
    status_code = 429
    code = "too_many_attempts"


class BadRequestError(AppError):
    """Input passed validation but makes no sense, e.g. year_from after year_to (400)."""
    status_code = 400
    code = "bad_request"


class ModelUnavailableError(AppError):
    """Model server down, timing out or answering garbage."""

    status_code = 503
    code = "model_unavailable"


class SearchUnavailableError(AppError):
    """Qdrant down, index missing, or no embedding model - only search is affected."""

    status_code = 503
    code = "search_unavailable"


class StoreUnavailableError(AppError):
    """The app database (SQLite) cannot be used (503)."""
    status_code = 503
    code = "store_unavailable"
