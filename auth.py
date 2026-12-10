import sqlite3, hashlib, os, re
from pathlib import Path

DB_PATH=Path(__file__).resolve().parents[1]/"agriculture_users.db"

def _connect():
    return sqlite3.connect(DB_PATH)

def init_db():
    with _connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            salt TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")

def _hash(password,salt):
    return hashlib.pbkdf2_hmac("sha256",password.encode(),bytes.fromhex(salt),200000).hex()

def register_user(username,password):
    username=username.strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,30}",username):
        return False,"Username must be 3–30 characters (letters, numbers, _, ., -)."
    salt=os.urandom(16).hex()
    try:
        with _connect() as con:
            con.execute("INSERT INTO users(username,salt,password_hash) VALUES(?,?,?)",
                        (username,salt,_hash(password,salt)))
        return True,"Account created. You can now sign in."
    except sqlite3.IntegrityError:
        return False,"That username is already taken."

def login_user(username,password):
    with _connect() as con:
        row=con.execute("SELECT salt,password_hash FROM users WHERE username=?",(username.strip(),)).fetchone()
    if not row: return None
    return username.strip() if _hash(password,row[0])==row[1] else None
