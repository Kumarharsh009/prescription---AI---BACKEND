import os
import copy
from pathlib import Path

from dotenv import load_dotenv

try:
    from pymongo import MongoClient
    from pymongo.errors import PyMongoError
    PYMONGO_AVAILABLE = True
except ImportError:
    PYMONGO_AVAILABLE = False


# ============================================================
# 1. ENV
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

MONGODB_URI = os.getenv("MONGODB_URI", "").strip()
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "prescription_ai").strip()


# ============================================================
# 2. CLIENT (lazy)
# ============================================================

_client = None
_db = None
_connected = None


def _is_configured():
    """Return True if pymongo is available AND a URI is set."""
    return PYMONGO_AVAILABLE and bool(MONGODB_URI)


def get_database():
    """
    Return a (db, client) tuple, connecting lazily.

    If MongoDB is not configured/pymongo missing, returns (None, None).
    Never raises -- the rest of the app should treat a missing DB
    as a non-fatal condition.
    """
    global _client, _db, _connected

    if _connected is not None:
        return _db, _client

    if not _is_configured():
        _connected = False
        return None, None

    try:
        _client = MongoClient(
            MONGODB_URI,
            serverSelectionTimeoutMS=4000
        )
        # Force a connection check.
        _client.admin.command("ping")
        _db = _client[MONGODB_DATABASE]
        _connected = True
        print(f"[database] Connected to MongoDB db='{MONGODB_DATABASE}'")
    except Exception as exc:
        print(f"[database] MongoDB connection failed: {exc}")
        _client = None
        _db = None
        _connected = False

    return _db, _client


# ============================================================
# 3. SAVE ANALYSIS
# ============================================================

def save_analysis(analysis):
    """
    Insert an analysis document into the 'prescriptions' collection.

    Returns the inserted _id (as string) on success, or None when
    MongoDB is unavailable / an error occurs.
    """
    db, _ = get_database()

    if db is None:
        return None

    try:
        collection = db["prescriptions"]
        # Insert a deep copy so we never mutate the caller's dict
        # (insert_one would otherwise add an _id ObjectId to it,
        # which FastAPI cannot serialize).
        doc = copy.deepcopy(analysis)
        result = collection.insert_one(doc)
        return str(result.inserted_id)
    except PyMongoError as exc:
        print(f"[database] save_analysis failed: {exc}")
        return None


# ============================================================
# 4. LIST ANALYSES (history)
# ============================================================

def list_analyses(limit=20):
    """
    Return the most recent analyses, newest first.

    Returns a list of dicts (already JSON-serializable), or an empty
    list when MongoDB is unavailable.
    """
    db, _ = get_database()

    if db is None:
        return []

    try:
        collection = db["prescriptions"]
        docs = collection.find().sort(
            "_id", -1
        ).limit(limit)

        results = []
        for doc in docs:
            doc["_id"] = str(doc["_id"])
            results.append(doc)

        return results
    except PyMongoError as exc:
        print(f"[database] list_analyses failed: {exc}")
        return []


# ============================================================
# 5. STATUS
# ============================================================

def database_status():
    """
    Return a small dict describing the DB connection state.
    Useful for a /api/health or diagnostics endpoint.
    """
    db, _ = get_database()

    if db is None:
        return {
            "connected": False,
            "configured": _is_configured(),
            "pymongo_available": PYMONGO_AVAILABLE,
            "database": MONGODB_DATABASE,
        }

    return {
        "connected": True,
        "configured": True,
        "pymongo_available": True,
        "database": MONGODB_DATABASE,
    }

