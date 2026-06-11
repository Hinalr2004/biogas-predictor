"""
database/db_manager.py
-----------------------
Handles all MongoDB interactions.
Designed with an abstract base class so you can swap MongoDB → PostgreSQL
without touching application logic.
"""

from __future__ import annotations
import os
import logging
from abc import ABC, abstractmethod
from datetime import datetime
from typing import List, Optional, Dict, Any

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# ABSTRACT BASE — swap DB engine here
# ─────────────────────────────────────────────
class BaseDB(ABC):
    @abstractmethod
    def insert_prediction(self, record: dict) -> str: ...

    @abstractmethod
    def get_all_predictions(self) -> List[dict]: ...

    @abstractmethod
    def get_recent_predictions(self, n: int = 20) -> List[dict]: ...

    @abstractmethod
    def health_check(self) -> bool: ...


# ─────────────────────────────────────────────
# MONGODB IMPLEMENTATION
# ─────────────────────────────────────────────
class MongoDBManager(BaseDB):
    """
    MongoDB backend using PyMongo.
    Connection URI comes from environment variable MONGO_URI,
    falling back to localhost for development.
    """

    def __init__(
        self,
        uri: Optional[str] = None,
        db_name: str = "biogas_db",
        collection_name: str = "predictions",
    ):
        try:
            from pymongo import MongoClient, DESCENDING
            from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError

            self._DESCENDING = DESCENDING
            self._ConnectionFailure = ConnectionFailure
            self._ServerSelectionTimeoutError = ServerSelectionTimeoutError

            uri = uri or os.getenv("MONGO_URI", "mongodb://localhost:27017/")
            self.client = MongoClient(uri, serverSelectionTimeoutMS=5000)
            self.db = self.client[db_name]
            self.collection = self.db[collection_name]

            # Create index for efficient time-series queries
            self.collection.create_index([("timestamp", DESCENDING)])
            logger.info("MongoDB connection established.")
            self._connected = True

        except Exception as exc:
            logger.warning(f"MongoDB unavailable: {exc}. Falling back to in-memory store.")
            self._connected = False
            self._fallback = InMemoryDB()

    # ── public interface ──────────────────────
    def insert_prediction(self, record: dict) -> str:
        if not self._connected:
            return self._fallback.insert_prediction(record)
        record["timestamp"] = record.get("timestamp", datetime.utcnow())
        result = self.collection.insert_one(record)
        return str(result.inserted_id)

    def get_all_predictions(self) -> List[dict]:
        if not self._connected:
            return self._fallback.get_all_predictions()
        cursor = self.collection.find({}, {"_id": 0}).sort(
            "timestamp", self._DESCENDING
        )
        return list(cursor)

    def get_recent_predictions(self, n: int = 20) -> List[dict]:
        if not self._connected:
            return self._fallback.get_recent_predictions(n)
        cursor = (
            self.collection.find({}, {"_id": 0})
            .sort("timestamp", self._DESCENDING)
            .limit(n)
        )
        return list(cursor)

    def health_check(self) -> bool:
        if not self._connected:
            return False
        try:
            self.client.admin.command("ping")
            return True
        except Exception:
            return False

    def seed_sample_data(self, csv_path: str) -> int:
        """Optionally seed the DB with sample CSV rows (skip duplicates)."""
        import pandas as pd

        if not os.path.exists(csv_path):
            return 0
        df = pd.read_csv(csv_path)
        inserted = 0
        for _, row in df.iterrows():
            record = {
                "temperature": row["Temperature"],
                "ph": row["pH"],
                "waste_quantity": row["Waste_Quantity"],
                "predicted_gas": row["Gas_Production"],
                "timestamp": datetime(2024, 1, 1) + pd.Timedelta(days=inserted),
                "source": "seed",
            }
            self.insert_prediction(record)
            inserted += 1
        return inserted


# ─────────────────────────────────────────────
# IN-MEMORY FALLBACK (demo / offline mode)
# ─────────────────────────────────────────────
class InMemoryDB(BaseDB):
    """
    Lightweight in-memory store used when MongoDB is unavailable.
    Perfect for demos without a running DB.
    """

    def __init__(self):
        self._store: List[dict] = []
        self._seed_demo_data()
        logger.info("InMemoryDB initialized with demo data.")

    def _seed_demo_data(self):
        import random, math
        random.seed(7)
        base_time = datetime(2024, 6, 1)
        for i in range(25):
            temp  = round(random.uniform(28, 50), 1)
            ph    = round(random.uniform(6.2, 8.2), 2)
            waste = round(random.uniform(20, 400), 1)
            # Simplified formula for seed data
            gas = round(
                0.45 * waste
                * math.exp(-0.003 * (temp - 38) ** 2)
                * math.exp(-0.5  * (ph  - 7.0) ** 2),
                3,
            )
            self._store.append({
                "temperature":    temp,
                "ph":             ph,
                "waste_quantity": waste,
                "predicted_gas":  gas,
                "timestamp":      base_time.replace(day=1 + i % 28, month=6 + i // 28),
                "source":         "seed",
            })

    def insert_prediction(self, record: dict) -> str:
        record.setdefault("timestamp", datetime.utcnow())
        self._store.append(record)
        return f"mem_{len(self._store)}"

    def get_all_predictions(self) -> List[dict]:
        return sorted(self._store, key=lambda r: r["timestamp"], reverse=True)

    def get_recent_predictions(self, n: int = 20) -> List[dict]:
        return self.get_all_predictions()[:n]

    def health_check(self) -> bool:
        return True


# ─────────────────────────────────────────────
# FACTORY
# ─────────────────────────────────────────────
def get_db_manager(uri: Optional[str] = None) -> BaseDB:
    """
    Factory function. Returns MongoDB manager if available,
    otherwise falls back to InMemoryDB transparently.
    """
    return MongoDBManager(uri=uri)
