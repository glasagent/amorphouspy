"""Bearer-token authentication and caller-identity logging for the amorphouspy API."""

import logging
import secrets
from collections.abc import Mapping
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import API_TOKEN

logger = logging.getLogger(__name__)

# When API_TOKEN is not set, the scheme is optional (no lock icon, no enforcement).
# When set, the scheme is required and Swagger shows the Authorize button.
_scheme = HTTPBearer(auto_error=bool(API_TOKEN))


def caller_identity(headers: Mapping[str, str] | None) -> dict:
    """Identity of the end user forwarded by an upstream gateway.

    The JWT in ``X-Forwarded-Authorization`` is decoded **without** signature
    verification, so the result is informational only (logging) and must never
    be used for access control.
    """
    headers = headers or {}
    claims: dict = {}
    auth = headers.get("x-forwarded-authorization", "")
    if auth.lower().startswith("bearer "):
        try:
            claims = jwt.decode(auth[7:], options={"verify_signature": False})
        except jwt.PyJWTError:
            logger.debug("Could not decode X-Forwarded-Authorization token")
    return {
        "email": headers.get("x-user-email") or claims.get("preferred_username") or claims.get("upn"),
        "name": claims.get("name"),
        "oid": claims.get("oid"),  # stable Entra user id
        "roles": claims.get("roles", []),
    }


def format_identity(identity: dict) -> str:
    """Compact ``key=value`` rendering of :func:`caller_identity`, omitting empty fields."""
    parts = [f"{k}={v}" for k, v in identity.items() if v]
    return " ".join(parts) or "anonymous"


def verify_token(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_scheme)],
) -> None:
    """Validate the bearer token if API_TOKEN is configured and log the caller."""
    logger.info("REST %s %s by %s", request.method, request.url.path, format_identity(caller_identity(request.headers)))

    if not API_TOKEN:
        return

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
        )

    if not secrets.compare_digest(credentials.credentials, API_TOKEN):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid bearer token",
        )
