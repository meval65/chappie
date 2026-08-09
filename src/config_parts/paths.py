import os


def _resolve_storage_dir() -> str:
    raw = str(os.getenv("STORAGE_DIR", "") or "").strip()
    norm = os.path.normpath(raw) if raw else ""
    placeholders = {"", ".", "storage", os.path.normpath("./storage"), os.path.normpath(".\\storage")}
    if norm in placeholders:
        return "storage"
    return raw

STORAGE_DIR = _resolve_storage_dir()
RUNTIME_DIR = os.path.join(STORAGE_DIR, "runtime")
DATABASE_DIR = os.path.join(STORAGE_DIR, "database")
WORKER_DIR = os.path.join(STORAGE_DIR, "worker")

TERMINAL_DIR = os.path.join(RUNTIME_DIR, "terminal")
AI_WORKSPACE_DIR = os.path.join(TERMINAL_DIR, "workspace")
LOG_DIR = os.path.join(AI_WORKSPACE_DIR, "logs")
SESSION_DIR = os.path.join(STORAGE_DIR, "sessions")
TEMP_DIR = os.path.join(RUNTIME_DIR, "temp")
TEMP_INBOUND_DIR = os.path.join(TEMP_DIR, "inbound")

def ensure_storage_layout():
    os.makedirs(STORAGE_DIR, exist_ok=True)
    os.makedirs(RUNTIME_DIR, exist_ok=True)
    os.makedirs(TERMINAL_DIR, exist_ok=True)
    os.makedirs(AI_WORKSPACE_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SESSION_DIR, exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(TEMP_INBOUND_DIR, exist_ok=True)
    os.makedirs(DATABASE_DIR, exist_ok=True)
    os.makedirs(WORKER_DIR, exist_ok=True)