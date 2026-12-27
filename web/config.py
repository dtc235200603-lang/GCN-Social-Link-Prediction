import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv_if_present() -> None:
    """Đọc file .env tại thư mục gốc dự án (nếu có) mà không cần cài thêm thư viện ngoài."""
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv_if_present()

APP_ENV: str = os.getenv("APP_ENV", "development").strip().lower()
HOST: str = os.getenv("HOST", "127.0.0.1").strip()
PORT: int = int(os.getenv("PORT", "8000"))

LOW_MEMORY_MODE: bool = os.getenv("LOW_MEMORY_MODE", "0").strip().lower() in {"1", "true", "yes"}
MAX_CACHED_DATASETS: int = max(1, int(os.getenv("MAX_CACHED_DATASETS", "1" if LOW_MEMORY_MODE else "2")))
ENABLE_MODE2_TRAINING: bool = os.getenv("ENABLE_MODE2_TRAINING", "1").strip().lower() in {"1", "true", "yes"}

DATABASE_URL: str = os.getenv("DATABASE_URL", "").strip()

DATA_DIR: Path = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data")))
SPLITS_DIR: Path = DATA_DIR / "splits"
PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = Path(os.getenv("MODELS_DIR", str(PROJECT_ROOT / "models")))
RESULTS_DIR: Path = Path(os.getenv("RESULTS_DIR", str(PROJECT_ROOT / "results")))
TABLES_DIR: Path = RESULTS_DIR / "tables"
FIGURES_DIR: Path = RESULTS_DIR / "figures"

SQLITE_DB_PATH: Path = PROCESSED_DIR / "web_history.db"

