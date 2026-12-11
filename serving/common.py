"""Shared auth and user store for user_app and admin_app.

Both apps keep users and the audit log in Postgres (tables `users` and
`audit_logs` from migrations/001_init_all_features.sql, mapped in models.py).

Each app signs its own tokens with its own secret (JWT_SECRET), so a token
issued by one app is never accepted by the other.

Env:
  DATABASE_URL  e.g. postgresql+psycopg://user:pass@host:5432/sentinel
  JWT_SECRET    at least 32 characters; the app refuses to start without it
  CORS_ORIGINS  comma-separated browser origins allowed to call the app
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Callable, Iterator, Optional

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from sqlalchemy import create_engine, func, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import AuditLog, User  

logger = logging.getLogger("serving")

ALGORITHM = "HS256"
_MIN_SECRET_LEN = 32
_BCRYPT_MAX_BYTES = 72


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is not set")
    return value


def load_jwt_secret() -> str:
    secret = require_env("JWT_SECRET")
    if len(secret) < _MIN_SECRET_LEN or "change-in-production" in secret:
        raise RuntimeError(f"JWT_SECRET must be a random value of at least {_MIN_SECRET_LEN} characters")
    return secret


def cors_origins() -> list[str]:
    return [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]


# --------------------------------------------------------------------------- #
# Passwords
# --------------------------------------------------------------------------- #


def validate_password(password: str) -> None:
    if len(password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters")
    if len(password.encode()) > _BCRYPT_MAX_BYTES:
        raise HTTPException(400, f"Password must be at most {_BCRYPT_MAX_BYTES} bytes")


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), password_hash.encode())
    except ValueError:  # malformed hash or over-long password
        return False


# --------------------------------------------------------------------------- #
# Tokens
# --------------------------------------------------------------------------- #


class RoleEnum(str, Enum):
    USER = "user"
    ADMIN = "admin"


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class TokenPayload(BaseModel):
    sub: str
    role: RoleEnum
    exp: datetime
    iat: datetime


class TokenService:
    def __init__(self, secret: str, ttl_minutes: int):
        self.secret = secret
        self.ttl = timedelta(minutes=ttl_minutes)

    def issue(self, username: str, role: RoleEnum) -> TokenResponse:
        now = datetime.now(timezone.utc)
        token = jwt.encode(
            {"sub": username, "role": role.value, "iat": now, "exp": now + self.ttl},
            self.secret,
            algorithm=ALGORITHM,
        )
        return TokenResponse(access_token=token, expires_in=int(self.ttl.total_seconds()))

    def decode(self, token: str) -> Optional[TokenPayload]:
        try:
            p = jwt.decode(token, self.secret, algorithms=[ALGORITHM], options={"require": ["sub", "role", "exp", "iat"]})
            return TokenPayload(
                sub=p["sub"],
                role=RoleEnum(p["role"]),
                exp=datetime.fromtimestamp(p["exp"], timezone.utc),
                iat=datetime.fromtimestamp(p["iat"], timezone.utc),
            )
        except (jwt.InvalidTokenError, ValueError):
            return None


_bearer = HTTPBearer(auto_error=False)


def auth_dependency(tokens: TokenService, required_role: Optional[RoleEnum] = None) -> Callable:
    """FastAPI dependency: 401 without a valid token, 403 if the role doesn't match."""

    def dependency(creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)) -> TokenPayload:
        payload = tokens.decode(creds.credentials) if creds else None
        if payload is None:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, "Could not validate credentials",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if required_role and payload.role != required_role:
            logger.warning("user %s with role %s denied %s access", payload.sub, payload.role.value, required_role.value)
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"{required_role.value.capitalize()} role required")
        return payload

    return dependency


# --------------------------------------------------------------------------- #
# User store (Postgres)
# --------------------------------------------------------------------------- #


class UserExists(Exception):
    pass


class UserStore:
    def __init__(self, database_url: str):
        # Small pool per instance: Cloud SQL's connection limit is shared by every
        # instance of every app (see infra/serving.tf).
        self.engine = create_engine(
            database_url,
            pool_pre_ping=True,
            pool_size=int(os.environ.get("DB_POOL_SIZE", "2")),
            max_overflow=int(os.environ.get("DB_MAX_OVERFLOW", "3")),
        )
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)

    def check_schema(self) -> None:
        missing = {"users", "audit_logs"} - set(inspect(self.engine).get_table_names())
        if missing:
            raise RuntimeError(f"database is missing tables {sorted(missing)}; run `python -m serving.migrate` first")

    @contextmanager
    def session(self) -> Iterator[Session]:
        with self._sessions() as s, s.begin():
            yield s

    def get(self, username: str) -> Optional[User]:
        with self.session() as s:
            return s.scalar(select(User).where(User.username == username))

    def create(self, username: str, password: str, email: str, role: RoleEnum) -> User:
        user = User(username=username, email=email.strip().lower(), password_hash=hash_password(password),
                    role=role.value, is_active=True)
        try:
            with self.session() as s:
                s.add(user)
        except IntegrityError as exc:
            if getattr(exc.orig, "sqlstate", None) == "23505":  # unique_violation
                raise UserExists(username) from exc
            raise
        return user

    def authenticate(self, username: str, password: str) -> Optional[User]:
        user = self.get(username)
        if user is None or not user.is_active or not verify_password(password, user.password_hash or ""):
            return None
        return user

    def list(self) -> list[User]:
        with self.session() as s:
            return list(s.scalars(select(User).order_by(User.id)))

    def count(self) -> int:
        with self.session() as s:
            return s.scalar(select(func.count()).select_from(User))

    def set_role(self, username: str, role: RoleEnum) -> bool:
        with self.session() as s:
            user = s.scalar(select(User).where(User.username == username))
            if user is None:
                return False
            user.role = role.value
            return True

    def delete(self, username: str) -> bool:
        """Raises IntegrityError if other rows (e.g. audit entries) still reference the user."""
        with self.session() as s:
            user = s.scalar(select(User).where(User.username == username))
            if user is None:
                return False
            s.delete(user)
            return True

    # ---- audit log ----

    def audit(self, actor: str, action: str, resource: str, status_code: int = 200,
              ip_address: Optional[str] = None) -> None:
        with self.session() as s:
            actor_id = s.scalar(select(User.id).where(User.username == actor))
            s.add(AuditLog(user_id=actor_id, action=action, resource=resource, status_code=status_code,
                           ip_address=ip_address, timestamp=datetime.now(timezone.utc).replace(tzinfo=None)))
        logger.info("AUDIT %s %s %s %s", actor, action, resource, status_code)

    def audit_entries(self, limit: int = 500) -> list[dict]:
        with self.session() as s:
            rows = s.execute(
                select(AuditLog, User.username).join(User, AuditLog.user_id == User.id, isouter=True)
                .order_by(AuditLog.id.desc()).limit(limit)
            ).all()
        return [
            {"timestamp": a.timestamp.isoformat(), "username": name, "action": a.action,
             "resource": a.resource, "status_code": a.status_code}
            for a, name in rows
        ]
