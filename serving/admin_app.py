"""Sentinel Cloud Vision - admin application.

Admin-only API on its own port/domain. Shares the user store with user_app
but signs tokens with its own secret, so user_app tokens are rejected here.
Create the first admin with `python -m serving.create_admin <username>`.

Run:  uvicorn serving.admin_app:create_app --factory --port 8002
Env:  DATABASE_URL, JWT_SECRET, CORS_ORIGINS (see serving/common.py)
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest
from pydantic import BaseModel
from sqlalchemy.exc import IntegrityError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serving.common import (  # noqa: E402
    RoleEnum, TokenPayload, TokenResponse, TokenService, UserStore,
    auth_dependency, cors_origins, load_jwt_secret, require_env,
)

logger = logging.getLogger("admin_app")
TOKEN_TTL_MINUTES = 15  # shorter than user tokens

ADMIN_ACTIONS = Counter("admin_actions_total", "Total admin actions", ["action", "status"])
AUTH_ATTEMPTS = Counter("admin_auth_attempts", "Admin auth attempts", ["result"])


class AdminCredentials(BaseModel):
    username: str
    password: str


def create_app(store: Optional[UserStore] = None, jwt_secret: Optional[str] = None) -> FastAPI:
    tokens = TokenService(jwt_secret or load_jwt_secret(), TOKEN_TTL_MINUTES)
    store = store or UserStore(require_env("DATABASE_URL"))
    store.check_schema()
    current_admin = auth_dependency(tokens, required_role=RoleEnum.ADMIN)

    app = FastAPI(title="Sentinel Cloud Vision - Admin App")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    def audit(admin: TokenPayload, request: Request, action: str, resource: str, code: int = 200):
        store.audit(admin.sub, action, resource, code, request.client.host if request.client else None)
        ADMIN_ACTIONS.labels(action=action.lower(), status="success" if code < 400 else "error").inc()

    @app.get("/")
    def root():
        return {
            "app": "admin",
            "status": "running",
            "endpoints": {"public": ["/health", "/auth/admin-login"],
                          "admin": ["/users", "/promote", "/users/{username}", "/audit-log",
                                    "/system-stats", "/metrics"]},
        }

    @app.get("/health")
    def health():
        return {"status": "healthy", "app": "admin", "timestamp": datetime.now(timezone.utc).isoformat()}

    @app.post("/auth/admin-login", response_model=TokenResponse)
    def admin_login(credentials: AdminCredentials):
        user = store.authenticate(credentials.username, credentials.password)
        if user is None or user.role != RoleEnum.ADMIN.value:
            AUTH_ATTEMPTS.labels(result="failed").inc()
            logger.warning("failed admin login: %s", credentials.username)
            raise HTTPException(401, "Invalid credentials or not an admin")  # same answer either way
        AUTH_ATTEMPTS.labels(result="success").inc()
        return tokens.issue(user.username, RoleEnum.ADMIN)

    @app.get("/users")
    def list_users(request: Request, admin: TokenPayload = Depends(current_admin)):
        audit(admin, request, "LIST_USERS", "user_database")
        users = [{"username": u.username, "role": u.role, "email": u.email, "is_active": u.is_active,
                  "created_at": u.created_at.isoformat() if u.created_at else None} for u in store.list()]
        return {"users": users, "count": len(users)}

    @app.post("/promote")
    def promote(username: str, request: Request, admin: TokenPayload = Depends(current_admin)):
        if not store.set_role(username, RoleEnum.ADMIN):
            raise HTTPException(404, "User not found")
        audit(admin, request, "PROMOTE_TO_ADMIN", f"user:{username}")
        return {"message": f"User {username} promoted to admin"}

    @app.delete("/users/{username}")
    def delete_user(username: str, request: Request, admin: TokenPayload = Depends(current_admin)):
        if username == admin.sub:
            raise HTTPException(400, "Cannot delete your own account")
        try:
            deleted = store.delete(username)
        except IntegrityError:
            raise HTTPException(409, "User has audit history or other records; it cannot be deleted")
        if not deleted:
            raise HTTPException(404, "User not found")
        audit(admin, request, "DELETE_USER", f"user:{username}")
        return {"message": f"User {username} deleted"}

    @app.get("/audit-log")
    def audit_log(request: Request, admin: TokenPayload = Depends(current_admin)):
        audit(admin, request, "VIEW_AUDIT_LOG", "audit_log")
        entries = store.audit_entries()
        return {"audit_log": entries, "count": len(entries)}

    @app.get("/system-stats")
    def system_stats(request: Request, admin: TokenPayload = Depends(current_admin)):
        audit(admin, request, "VIEW_SYSTEM_STATS", "system")
        return {"total_users": store.count(), "server_time": datetime.now(timezone.utc).isoformat()}

    @app.get("/metrics")
    def metrics(request: Request, admin: TokenPayload = Depends(current_admin)):
        audit(admin, request, "VIEW_METRICS", "prometheus")
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
