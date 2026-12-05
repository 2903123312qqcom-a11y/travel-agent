"""Local accounts with salted password hashes and login throttling."""
import hashlib
import hmac
import re
import secrets
import sqlite3
import time
from uuid import uuid4
from chat_history_manager import ChatHistoryManager


class AuthManager:
    ITERATIONS = 600_000

    def __init__(self, db_path=None):
        self.store = ChatHistoryManager(db_path)
        conn = self.store._get_connection()
        try:
            with conn:
                conn.execute("""CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE,
                    salt TEXT NOT NULL, password_hash TEXT NOT NULL,
                    failures INTEGER NOT NULL DEFAULT 0, locked_until REAL NOT NULL DEFAULT 0)""")
        finally:
            conn.close()

    @staticmethod
    def normalize_username(username):
        username = username.strip().lower()
        if not re.fullmatch(r"[a-z0-9_]{3,32}", username):
            raise ValueError("用户名须为 3–32 位英文字母、数字或下划线")
        return username

    @classmethod
    def _hash(cls, password, salt):
        return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), cls.ITERATIONS).hex()

    def register(self, username, password):
        username = self.normalize_username(username)
        if not 10 <= len(password) <= 128:
            raise ValueError("密码须为 10–128 个字符")
        salt = secrets.token_hex(16)
        password_hash = self._hash(password, salt)
        user_id = uuid4().hex
        conn = self.store._get_connection()
        try:
            with conn:
                try:
                    conn.execute("INSERT INTO users(user_id,username,salt,password_hash) VALUES (?,?,?,?)",
                                 (user_id, username, salt, password_hash))
                except sqlite3.IntegrityError as error:
                    raise ValueError("用户名已存在") from error
            return user_id
        finally:
            conn.close()

    def authenticate(self, username, password):
        username = self.normalize_username(username)
        if len(password) > 128:
            return None
        conn = self.store._get_connection()
        try:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
                now = time.time()
                if row and row["locked_until"] > now:
                    return None
                candidate = self._hash(password, row["salt"] if row else "00" * 16)
                if row and hmac.compare_digest(candidate, row["password_hash"]):
                    conn.execute("UPDATE users SET failures=0,locked_until=0 WHERE user_id=?", (row["user_id"],))
                    return {"user_id": row["user_id"], "username": row["username"]}
                if row:
                    failures = row["failures"] + 1 if row["locked_until"] == 0 else 1
                    conn.execute("UPDATE users SET failures=?,locked_until=? WHERE user_id=?",
                                 (failures, now + 60 if failures >= 5 else 0, row["user_id"]))
                return None
        finally:
            conn.close()
