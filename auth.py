from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Cookie, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field

from .storage import connect

router = APIRouter(prefix="/api/auth", tags=["authentication"])
COOKIE_NAME = "tgad_session"
SESSION_DAYS = 14


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=48, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=10, max_length=256)


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 310_000)
    return f"{salt.hex()}:{digest.hex()}"


def _check_password(password: str, encoded: str) -> bool:
    try:
        salt_hex, digest_hex = encoded.split(":", 1)
        actual = _hash_password(password, bytes.fromhex(salt_hex)).split(":", 1)[1]
        return hmac.compare_digest(actual, digest_hex)
    except (ValueError, TypeError):
        return False


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def current_user(session: Annotated[str | None, Cookie(alias=COOKIE_NAME)] = None) -> dict:
    if not session:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Please sign in to continue.")
    now = datetime.now(timezone.utc).isoformat()
    with connect() as con:
        row = con.execute("SELECT users.id, users.username FROM sessions JOIN users ON users.id=sessions.user_id WHERE sessions.token_hash=? AND sessions.expires_at>?", (_token_digest(session), now)).fetchone()
    if not row:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Your session expired. Please sign in again.")
    return {"id": row["id"], "username": row["username"]}


def _start_session(user_id: str, response: Response) -> None:
    token = secrets.token_urlsafe(36)
    expiry = datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)
    with connect() as con:
        con.execute("INSERT INTO sessions(token_hash,user_id,expires_at) VALUES(?,?,?)", (_token_digest(token), user_id, expiry.isoformat()))
        con.execute("DELETE FROM sessions WHERE expires_at<=?", (datetime.now(timezone.utc).isoformat(),))
    response.set_cookie(COOKIE_NAME, token, httponly=True, samesite="lax", secure=False, max_age=SESSION_DAYS * 86400, path="/")


@router.post("/register")
def register(data: Credentials, response: Response):
    username = data.username.strip()
    if len(username) < 3:
        raise HTTPException(422, "Username must have at least 3 characters.")
    user_id = uuid4().hex
    try:
        with connect() as con:
            con.execute("INSERT INTO users(id,username,password_hash,created_at) VALUES(?,?,?,?)", (user_id, username, _hash_password(data.password), datetime.now(timezone.utc).isoformat()))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "That username is already registered.")
    _start_session(user_id, response)
    return {"id": user_id, "username": username}


@router.post("/login")
def login(data: Credentials, response: Response):
    with connect() as con:
        row = con.execute("SELECT id,username,password_hash FROM users WHERE username=?", (data.username.strip(),)).fetchone()
    if not row or not _check_password(data.password, row["password_hash"]):
        raise HTTPException(401, "Username or password is incorrect.")
    _start_session(row["id"], response)
    return {"id": row["id"], "username": row["username"]}


@router.post("/logout")
def logout(response: Response, session: Annotated[str | None, Cookie(alias=COOKIE_NAME)] = None):
    if session:
        with connect() as con:
            con.execute("DELETE FROM sessions WHERE token_hash=?", (_token_digest(session),))
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True}


@router.get("/me")
def me(user: dict = Depends(current_user)):
    return user

