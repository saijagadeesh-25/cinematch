"""Application errors and the single JSON error format every endpoint returns:

{"error": {"code": "...", "message": "...", "request_id": "..."}}
"""

from __future__ import annotations


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class BadRequestError(AppError):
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
    status_code = 503
    code = "store_unavailable"
