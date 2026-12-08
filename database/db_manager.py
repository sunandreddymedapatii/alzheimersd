import sqlite3
import hashlib
from datetime import datetime

DB_NAME = "hospital.db"


def init_db():

    conn = sqlite3.connect(DB_NAME)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS records(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_name TEXT,
        age INTEGER,
        diagnosis TEXT,
        confidence REAL,
        scan_hash TEXT,
        timestamp TEXT
    )
    """)

    conn.commit()
    conn.close()


def hash_scan(image_bytes):

    return hashlib.sha256(image_bytes).hexdigest()


def insert_record(name, age, diagnosis, confidence, scan_hash):

    conn = sqlite3.connect(DB_NAME)

    conn.execute(
        "INSERT INTO records (patient_name, age, diagnosis, confidence, scan_hash, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
        (name, age, diagnosis, confidence, scan_hash, datetime.now())
    )

    conn.commit()
    conn.close()