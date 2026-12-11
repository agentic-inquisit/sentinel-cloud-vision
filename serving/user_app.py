"""Sentinel Cloud Vision - user application.

Public sign-up/login plus the user features. Admin features live only in
admin_app; tokens from this app always carry the "user" role and are signed
with this app's own secret.

Run:  uvicorn serving.user_app:create_app --factory --port 8000
Env:  DATABASE_URL, JWT_SECRET, CORS_ORIGINS (see serving/common.py)
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter
from pydantic import BaseModel, Field

# PAUSED: /generate-video. Imports used only by it; restore them with the route.
# import os
# import secrets
# import tempfile
# import cv2
# import numpy as np
# from fastapi.responses import FileResponse
# from starlette.background import BackgroundTask

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge.preprocess import run_pipeline  # noqa: E402
from serving.common import (  # noqa: E402
    RoleEnum, TokenPayload, TokenResponse, TokenService, UserExists, UserStore,
    auth_dependency, cors_origins, load_jwt_secret, require_env, validate_password,
)

logger = logging.getLogger("user_app")
TOKEN_TTL_MINUTES = 30
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

USER_ACTIONS = Counter("user_actions_total", "Total user actions", ["action", "status"])
# PAUSED: /generate-video
# VIDEO_GEN_TOTAL = Counter("video_generation_total", "Video generation requests", ["status"])


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str


class SignupRequest(Credentials):
    email: str = Field(max_length=255, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")  # users.email is NOT NULL


# PAUSED: /generate-video. It only ever returned a placeholder clip, because no
# text-to-video model is hosted. Restore this block, the route in create_app,
# the imports above and the dashboard card in web/index.html together.
#
# class VideoRequest(BaseModel):
#     prompt: str = Field(min_length=1, max_length=200)
#
#
# def render_placeholder_video(prompt: str) -> tuple[str, str]:
#     """Placeholder until a real text-to-video model is hosted: 3 s of shifting
#     colour with the prompt drawn on it. WebM/VP8 so browsers can play it."""
#     width, height, fps, seconds = 640, 480, 24, 3
#     for ext, fourcc, media_type in (("webm", "VP80", "video/webm"), ("mp4", "mp4v", "video/mp4")):
#         path = os.path.join(tempfile.gettempdir(), f"sentinel_video_{secrets.token_hex(8)}.{ext}")
#         out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), fps, (width, height))
#         if out.isOpened():
#             break
#         out.release()
#     else:
#         raise RuntimeError("no usable video encoder in this OpenCV build")
#     try:
#         for i in range(fps * seconds):
#             frame = np.empty((height, width, 3), dtype=np.uint8)
#             frame[:] = ((i * 2) % 255, 100, (i * 5) % 255)
#             cv2.putText(frame, f"Prompt: {prompt}"[:60], (30, height // 2), cv2.FONT_HERSHEY_SIMPLEX,
#                         0.8, (255, 255, 255), 2, cv2.LINE_AA)
#             cv2.putText(frame, "placeholder: no video model hosted yet", (30, height - 40),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
#             out.write(frame)
#     finally:
#         out.release()
#     return path, media_type


def create_app(store: Optional[UserStore] = None, jwt_secret: Optional[str] = None) -> FastAPI:
    tokens = TokenService(jwt_secret or load_jwt_secret(), TOKEN_TTL_MINUTES)
    store = store or UserStore(require_env("DATABASE_URL"))
    store.check_schema()
    current_user = auth_dependency(tokens)

    app = FastAPI(title="Sentinel Cloud Vision - User Terminal")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins(),
        allow_credentials=False,  # bearer tokens, no cookies
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.get("/")
    def root():
        return {
            "app": "user",
            "status": "running",
            "endpoints": {"public": ["/health", "/auth/signup", "/auth/login"],
                          "user": ["/preprocess"]},  # /generate-video paused
        }

    @app.get("/health")
    def health():
        return {"status": "healthy", "app": "user", "timestamp": datetime.now(timezone.utc).isoformat()}

    @app.post("/auth/signup", response_model=TokenResponse)
    def signup(user: SignupRequest):
        validate_password(user.password)
        try:
            store.create(user.username, user.password, user.email, RoleEnum.USER)  # never admin here
        except UserExists:
            raise HTTPException(400, "Username or email already exists")
        logger.info("user signed up: %s", user.username)
        return tokens.issue(user.username, RoleEnum.USER)

    @app.post("/auth/login", response_model=TokenResponse)
    def login(user: Credentials):
        if store.authenticate(user.username, user.password) is None:
            logger.warning("failed login: %s", user.username)
            raise HTTPException(401, "Invalid username or password")
        return tokens.issue(user.username, RoleEnum.USER)  # admins log in on admin_app

    @app.post("/preprocess")
    def preprocess(file: UploadFile = File(...), user: TokenPayload = Depends(current_user)):
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"image larger than {MAX_UPLOAD_BYTES} bytes")
        result = run_pipeline(data)
        if result["status"] == "error":
            USER_ACTIONS.labels(action="preprocess", status="error").inc()
            raise HTTPException(400, result["message"])
        USER_ACTIONS.labels(action="preprocess", status="success").inc()
        return result

    # PAUSED: /generate-video (see render_placeholder_video above)
    # @app.post("/generate-video")
    # def generate_video(request: VideoRequest, user: TokenPayload = Depends(current_user)):
    #     logger.info("video requested by %s", user.sub)
    #     try:
    #         path, media_type = render_placeholder_video(request.prompt)
    #     except RuntimeError as exc:
    #         VIDEO_GEN_TOTAL.labels(status="error").inc()
    #         raise HTTPException(500, str(exc))
    #     VIDEO_GEN_TOTAL.labels(status="success").inc()
    #     return FileResponse(path, media_type=media_type, filename=f"generated_video{Path(path).suffix}",
    #                         background=BackgroundTask(os.remove, path))

    return app
