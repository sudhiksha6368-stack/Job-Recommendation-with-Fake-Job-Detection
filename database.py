


import sqlite3
import hashlib
import secrets
import hmac

DB_NAME = "jobs.db"


def connect_db():
    return sqlite3.connect(DB_NAME)


def hash_password(password):
    salt = secrets.token_hex(16)
    hashed = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt.encode(),
        100000
    ).hex()

    return salt + "$" + hashed


def verify_password(password, stored):
    try:
        salt, old_hash = stored.split("$")

        new_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode(),
            salt.encode(),
            100000
        ).hex()

        return hmac.compare_digest(new_hash, old_hash)

    except ValueError:
        return False


def create_tables():
    conn = connect_db()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT,
            role TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            company TEXT,
            description TEXT,
            requirements TEXT,
            benefits TEXT,
            status TEXT DEFAULT 'Active'
        )
    """)

    cur.execute(
        "SELECT id FROM users WHERE username = ?",
        ("admin",)
    )

    if cur.fetchone() is None:
        cur.execute("""
            INSERT INTO users (username, password, role)
            VALUES (?, ?, ?)
        """, ("admin", hash_password("admin123"), "Admin"))

    conn.commit()
    conn.close()


def register_user(username, password):
    username = username.strip().lower()

    if not username or not password:
        return False, "Enter username and password."

    if len(username) < 3:
        return False, "Username must have at least 3 characters."

    if len(password) < 6:
        return False, "Password must have at least 6 characters."

    if username == "admin":
        return False, "This username is reserved."

    conn = connect_db()
    cur = conn.cursor()

    try:
        cur.execute("""
            INSERT INTO users (username, password, role)
            VALUES (?, ?, ?)
        """, (username, hash_password(password), "User"))

        conn.commit()
        return True, "Registration successful!"

    except sqlite3.IntegrityError:
        return False, "Username already exists."

    finally:
        conn.close()


def check_login(username, password):
    conn = connect_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT password, role
        FROM users
        WHERE username = ?
    """, (username.strip().lower(),))

    result = cur.fetchone()
    conn.close()

    if result and verify_password(password, result[0]):
        return result[1]

    return None


create_tables()