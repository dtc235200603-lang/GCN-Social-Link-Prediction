"""
Lớp lưu trữ lịch sử truy vấn & phân tích đồ thị (sẵn sàng chuyển đổi mượt giữa
SQLite cục bộ trên Localhost và PostgreSQL trên Clever Cloud qua biến môi trường DATABASE_URL).
"""

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from web import config


class StorageService:
    def __init__(self, database_url: str = "", sqlite_path: Path | None = None) -> None:
        self.database_url = (database_url or config.DATABASE_URL).strip()
        self.sqlite_path = sqlite_path or config.SQLITE_DB_PATH
        self._lock = threading.Lock()
        self.backend_name = "sqlite"
        self.ready = False
        self._pg_driver = None
        self._init_storage()

    def _init_storage(self) -> None:
        if self.database_url.startswith(("postgres://", "postgresql://")):
            if self.database_url.startswith("postgres://"):
                self.database_url = "postgresql://" + self.database_url[len("postgres://"):]
            # Sẵn sàng kết nối PostgreSQL trên Clever Cloud khi cài psycopg hoặc psycopg2
            for drv_name in ("psycopg", "psycopg2"):
                try:
                    self._pg_driver = __import__(drv_name)
                    self.backend_name = f"postgresql ({drv_name})"
                    break
                except ImportError:
                    continue
            if self._pg_driver is not None:
                try:
                    self._init_postgres_schema()
                    self.ready = True
                    return
                except Exception:
                    # Nếu chưa kết nối được DB từ xa thì fallback an toàn về SQLite cục bộ
                    self._pg_driver = None
                    self.backend_name = "sqlite (fallback)"

        try:
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(self.sqlite_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS prediction_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        action_type TEXT NOT NULL,
                        dataset TEXT NOT NULL,
                        query_summary TEXT NOT NULL,
                        top_result TEXT NOT NULL,
                        inference_ms REAL NOT NULL
                    )
                    """
                )
                conn.commit()
            self.ready = True
        except Exception:
            self.ready = False

    def _connect_pg(self):
        return self._pg_driver.connect(self.database_url, connect_timeout=5)

    def _init_postgres_schema(self) -> None:
        conn = self._connect_pg()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS prediction_logs (
                        id SERIAL PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        action_type TEXT NOT NULL,
                        dataset TEXT NOT NULL,
                        query_summary TEXT NOT NULL,
                        top_result TEXT NOT NULL,
                        inference_ms DOUBLE PRECISION NOT NULL
                    )
                    """
                )
            conn.commit()
        finally:
            conn.close()

    def log_event(
        self,
        action_type: str,
        dataset: str,
        query_summary: str,
        top_result: str,
        inference_ms: float,
    ) -> None:
        if not self.ready:
            return
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self._lock:
            try:
                if self._pg_driver is not None:
                    conn = self._connect_pg()
                    try:
                        with conn.cursor() as cur:
                            cur.execute(
                                "INSERT INTO prediction_logs (created_at, action_type, dataset, query_summary, top_result, inference_ms) "
                                "VALUES (%s, %s, %s, %s, %s, %s)",
                                (ts, action_type, dataset, query_summary, top_result, float(inference_ms)),
                            )
                        conn.commit()
                    finally:
                        conn.close()
                else:
                    with sqlite3.connect(self.sqlite_path) as conn:
                        conn.execute(
                            "INSERT INTO prediction_logs (created_at, action_type, dataset, query_summary, top_result, inference_ms) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (ts, action_type, dataset, query_summary, top_result, float(inference_ms)),
                        )
                        conn.commit()
            except Exception:
                # Không bao giờ làm gián đoạn suy luận chỉ vì lỗi ghi log
                pass

    def list_recent(self, limit: int = 15) -> list[dict]:
        if not self.ready:
            return []
        limit = max(1, min(limit, 50))
        with self._lock:
            try:
                if self._pg_driver is not None:
                    conn = self._connect_pg()
                    try:
                        with conn.cursor() as cur:
                            cur.execute(
                                "SELECT id, created_at, action_type, dataset, query_summary, top_result, inference_ms "
                                "FROM prediction_logs ORDER BY id DESC LIMIT %s",
                                (limit,),
                            )
                            rows = cur.fetchall()
                    finally:
                        conn.close()
                else:
                    with sqlite3.connect(self.sqlite_path) as conn:
                        cur = conn.execute(
                            "SELECT id, created_at, action_type, dataset, query_summary, top_result, inference_ms "
                            "FROM prediction_logs ORDER BY id DESC LIMIT ?",
                            (limit,),
                        )
                        rows = cur.fetchall()

                return [
                    {
                        "id": r[0],
                        "created_at": r[1],
                        "action_type": r[2],
                        "dataset": r[3],
                        "query_summary": r[4],
                        "top_result": r[5],
                        "inference_ms": round(float(r[6]), 2),
                    }
                    for r in rows
                ]
            except Exception:
                return []

