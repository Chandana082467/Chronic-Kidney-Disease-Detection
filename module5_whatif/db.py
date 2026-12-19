"""SQLite storage for the CKD decision support app (doctors, patients, assessments)."""
import hashlib
import json
import os
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent / "ckd.db"


def _conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    return c


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000).hex()


def init():
    with _conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS doctors(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            full_name TEXT NOT NULL,
            salt BLOB NOT NULL,
            pw_hash TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS patients(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doctor_id INTEGER NOT NULL REFERENCES doctors(id),
            name TEXT NOT NULL,
            age INTEGER,
            gender TEXT,
            phone TEXT,
            created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS assessments(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL REFERENCES patients(id),
            taken_at TEXT NOT NULL,
            inputs TEXT NOT NULL,
            probability REAL NOT NULL,
            flagged INTEGER NOT NULL,
            gfr REAL NOT NULL,
            stage TEXT NOT NULL,
            notes TEXT);
        """)
        cols = [r[1] for r in c.execute("PRAGMA table_info(doctors)")]
        if "failed" not in cols:
            c.execute("ALTER TABLE doctors ADD COLUMN failed INTEGER NOT NULL DEFAULT 0")
        if "locked_until" not in cols:
            c.execute("ALTER TABLE doctors ADD COLUMN locked_until TEXT")
        if c.execute("SELECT COUNT(*) FROM doctors").fetchone()[0] == 0:
            create_doctor("doctor", "Demo Doctor", "ckd@123", _c=c)


def create_doctor(username, full_name, password, _c=None):
    salt = os.urandom(16)
    try:
        if _c is not None:
            _c.execute("INSERT INTO doctors(username,full_name,salt,pw_hash) VALUES(?,?,?,?)",
                       (username, full_name, salt, _hash(password, salt)))
        else:
            with _conn() as c:
                c.execute("INSERT INTO doctors(username,full_name,salt,pw_hash) VALUES(?,?,?,?)",
                          (username, full_name, salt, _hash(password, salt)))
        return True
    except sqlite3.IntegrityError:
        return False


def verify(username, password):
    with _conn() as c:
        r = c.execute("SELECT * FROM doctors WHERE username=?", (username,)).fetchone()
    if r and _hash(password, r["salt"]) == r["pw_hash"]:
        return {"id": r["id"], "name": r["full_name"]}
    return None


MAX_FAILS = 5
LOCK_MINUTES = 5


def login(username, password):
    """Return (doctor, message). Locks the account for 5 minutes after 5 wrong passwords."""
    with _conn() as c:
        r = c.execute("SELECT * FROM doctors WHERE username=?", (username,)).fetchone()
        if r is None:
            return None, "Wrong username or password"
        if r["locked_until"]:
            until = datetime.fromisoformat(r["locked_until"])
            if datetime.now() < until:
                mins = int((until - datetime.now()).total_seconds() // 60) + 1
                return None, f"Account locked after too many wrong attempts. Try again in {mins} min."
        if _hash(password, r["salt"]) == r["pw_hash"]:
            c.execute("UPDATE doctors SET failed=0, locked_until=NULL WHERE id=?", (r["id"],))
            return {"id": r["id"], "name": r["full_name"]}, ""
        fails = (r["failed"] or 0) + 1
        if fails >= MAX_FAILS:
            until = (datetime.now() + timedelta(minutes=LOCK_MINUTES)).isoformat(timespec="seconds")
            c.execute("UPDATE doctors SET failed=0, locked_until=? WHERE id=?", (until, r["id"]))
            return None, f"Too many wrong attempts. Account locked for {LOCK_MINUTES} minutes."
        c.execute("UPDATE doctors SET failed=? WHERE id=?", (fails, r["id"]))
        return None, f"Wrong username or password ({MAX_FAILS - fails} attempts left)"


def change_password(doctor_id, old, new):
    with _conn() as c:
        r = c.execute("SELECT * FROM doctors WHERE id=?", (doctor_id,)).fetchone()
        if r is None or _hash(old, r["salt"]) != r["pw_hash"]:
            return False
        salt = os.urandom(16)
        c.execute("UPDATE doctors SET salt=?, pw_hash=? WHERE id=?", (salt, _hash(new, salt), doctor_id))
        return True


def patient_exists(doctor_id, name, phone, exclude_id=None):
    with _conn() as c:
        r = c.execute("SELECT id FROM patients WHERE doctor_id=? AND LOWER(name)=LOWER(?) AND phone=? AND id<>?",
                      (doctor_id, name, phone, exclude_id or -1)).fetchone()
    return r is not None


def add_patient(doctor_id, name, age, gender, phone):
    with _conn() as c:
        cur = c.execute("INSERT INTO patients(doctor_id,name,age,gender,phone,created_at) VALUES(?,?,?,?,?,?)",
                        (doctor_id, name, age, gender, phone, datetime.now().isoformat(timespec="seconds")))
        return cur.lastrowid


def list_patients(doctor_id, search=""):
    with _conn() as c:
        rows = c.execute("""
            SELECT p.*, (SELECT COUNT(*) FROM assessments a WHERE a.patient_id=p.id) AS visits
            FROM patients p WHERE doctor_id=? AND name LIKE ? ORDER BY p.id DESC""",
                         (doctor_id, f"%{search}%")).fetchall()
    return [dict(r) for r in rows]


def get_patient(pid, doctor_id):
    with _conn() as c:
        r = c.execute("SELECT * FROM patients WHERE id=? AND doctor_id=?", (pid, doctor_id)).fetchone()
    return dict(r) if r else None


def save_assessment(pid, values, prob, flagged, gfr, stage, notes=""):
    with _conn() as c:
        c.execute("""INSERT INTO assessments(patient_id,taken_at,inputs,probability,flagged,gfr,stage,notes)
                     VALUES(?,?,?,?,?,?,?,?)""",
                  (pid, datetime.now().isoformat(timespec="seconds"), json.dumps(values),
                   prob, int(flagged), gfr, stage, notes))


def get_assessments(pid):
    with _conn() as c:
        rows = c.execute("SELECT * FROM assessments WHERE patient_id=? ORDER BY id", (pid,)).fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    if not df.empty:
        df["values"] = df["inputs"].apply(json.loads)
    return df


def update_patient(pid, doctor_id, name, age, gender, phone):
    with _conn() as c:
        c.execute("UPDATE patients SET name=?, age=?, gender=?, phone=? WHERE id=? AND doctor_id=?",
                  (name, age, gender, phone, pid, doctor_id))


def delete_assessment(aid, pid):
    with _conn() as c:
        c.execute("DELETE FROM assessments WHERE id=? AND patient_id=?", (aid, pid))


def delete_patient(pid, doctor_id):
    with _conn() as c:
        if c.execute("SELECT 1 FROM patients WHERE id=? AND doctor_id=?", (pid, doctor_id)).fetchone():
            c.execute("DELETE FROM assessments WHERE patient_id=?", (pid,))
            c.execute("DELETE FROM patients WHERE id=?", (pid,))