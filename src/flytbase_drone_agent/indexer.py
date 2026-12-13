"""Frame indexing and search system."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from .models import Alert, DetectedObject, VideoFrame


@dataclass
class SearchResult:
    """Result from a search query."""

    frame: VideoFrame
    score: float
    match_type: str  # "semantic", "time", "object", "alert"


class FrameIndexer:
    """Indexes video frames for fast querying by time, object, or semantic search."""

    def __init__(
        self,
        db_path: str | Path = "data/frames.db",
        chroma_path: str | Path = "data/chroma",
        embedding_model: str = "all-MiniLM-L6-v2",
        in_memory: bool = False,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.in_memory = in_memory or not Path(db_path).parent.exists()

        if self.in_memory:
            # Use in-memory ChromaDB for cloud deployment
            self.chroma_client = chromadb.Client(Settings(anonymized_telemetry=False))
        else:
            self.chroma_path = Path(chroma_path)
            self.chroma_path.mkdir(parents=True, exist_ok=True)
            self.chroma_client = chromadb.PersistentClient(
                path=str(self.chroma_path),
                settings=Settings(anonymized_telemetry=False),
            )

        # Initialize SQLite (creates tables if not exist)
        self._init_sqlite()

        # Get or create collection
        self.collection = self.chroma_client.get_or_create_collection(
            name="frame_embeddings",
            metadata={"hnsw:space": "cosine"},
        )

        # Load embedding model (lazy load to avoid startup delay)
        self._embedding_model_name = embedding_model
        self._embedder = None

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = SentenceTransformer(self._embedding_model_name)
        return self._embedder

    def _init_sqlite(self):
        """Initialize SQLite database schema."""
        with self._get_db() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS frames (
                    frame_index INTEGER PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    description TEXT NOT NULL,
                    image_path TEXT,
                    telemetry_json TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS frame_objects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    frame_index INTEGER NOT NULL,
                    object_id TEXT NOT NULL,
                    object_type TEXT NOT NULL,
                    vehicle_type TEXT,
                    color TEXT,
                    make_model TEXT,
                    confidence REAL,
                    location_name TEXT,
                    first_seen TEXT,
                    last_seen TEXT,
                    frame_indices TEXT,  -- JSON array
                    metadata_json TEXT,
                    FOREIGN KEY (frame_index) REFERENCES frames(frame_index)
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    location TEXT,
                    related_objects TEXT,  -- JSON array
                    rule_name TEXT,
                    acknowledged INTEGER DEFAULT 0,
                    metadata_json TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_frames_timestamp ON frames(timestamp);
                CREATE INDEX IF NOT EXISTS idx_objects_frame ON frame_objects(frame_index);
                CREATE INDEX IF NOT EXISTS idx_objects_type ON frame_objects(object_type);
                CREATE INDEX IF NOT EXISTS idx_objects_location ON frame_objects(location_name);
                CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts(timestamp);
                CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
            """)

    @contextmanager
    def _get_db(self):
        """Get database connection."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def index_frame(self, frame: VideoFrame) -> None:
        """Index a single frame with all its data."""
        with self._get_db() as conn:
            # Insert frame
            conn.execute(
                """
                INSERT OR REPLACE INTO frames
                (frame_index, timestamp, description, image_path, telemetry_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    frame.frame_index,
                    frame.timestamp.isoformat(),
                    frame.description,
                    frame.image_path,
                    json.dumps(frame.telemetry.to_dict()) if frame.telemetry else None,
                ),
            )

            # Insert detected objects
            for obj in frame.detected_objects:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO frame_objects
                    (frame_index, object_id, object_type, vehicle_type, color, make_model,
                     confidence, location_name, first_seen, last_seen, frame_indices, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        frame.frame_index,
                        obj.object_id,
                        obj.object_type.value,
                        obj.vehicle_type.value if obj.vehicle_type else None,
                        obj.color,
                        obj.make_model,
                        obj.confidence,
                        obj.location_name,
                        obj.first_seen.isoformat(),
                        obj.last_seen.isoformat(),
                        json.dumps(obj.frame_indices),
                        json.dumps(obj.metadata),
                    ),
                )

        # Add to semantic search index
        self._add_to_semantic_index(frame)

    def _add_to_semantic_index(self, frame: VideoFrame) -> None:
        """Add frame description to ChromaDB for semantic search."""
        # Create rich text for embedding
        text_parts = [frame.description]

        for obj in frame.detected_objects:
            text_parts.append(obj.description())
            if obj.make_model:
                text_parts.append(obj.make_model)
            if obj.color:
                text_parts.append(obj.color)

        # Add location and time context
        if frame.telemetry:
            text_parts.append(f"Altitude: {frame.telemetry.altitude_m}m")
            text_parts.append(f"Heading: {frame.telemetry.heading_deg}°")

        full_text = " | ".join(text_parts)

        # Generate embedding
        embedding = self.embedder.encode(full_text).tolist()

        # Store in ChromaDB
        self.collection.upsert(
            ids=[f"frame_{frame.frame_index}"],
            embeddings=[embedding],
            documents=[full_text],
            metadatas=[
                {
                    "frame_index": frame.frame_index,
                    "timestamp": frame.timestamp.isoformat(),
                    "has_objects": len(frame.detected_objects) > 0,
                    "object_count": len(frame.detected_objects),
                }
            ],
        )

    def index_alert(self, alert: Alert) -> None:
        """Index an alert."""
        with self._get_db() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO alerts
                (alert_id, timestamp, severity, title, message, location,
                 related_objects, rule_name, acknowledged, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    alert.timestamp.isoformat(),
                    alert.severity.value,
                    alert.title,
                    alert.message,
                    alert.location,
                    json.dumps(alert.related_objects),
                    alert.rule_name,
                    int(alert.acknowledged),
                    json.dumps(alert.metadata),
                ),
            )

    def search_by_time(
        self, start: datetime, end: datetime, limit: int = 100
    ) -> list[VideoFrame]:
        """Search frames by time range."""
        with self._get_db() as conn:
            rows = conn.execute(
                """
                SELECT * FROM frames
                WHERE timestamp BETWEEN ? AND ?
                ORDER BY timestamp
                LIMIT ?
                """,
                (start.isoformat(), end.isoformat(), limit),
            ).fetchall()

        return [self._row_to_frame(row) for row in rows]

    def search_by_object(
        self,
        object_type: str | None = None,
        vehicle_type: str | None = None,
        color: str | None = None,
        make_model: str | None = None,
        location: str | None = None,
        limit: int = 100,
    ) -> list[VideoFrame]:
        """Search frames by object properties."""
        try:
            query = "SELECT DISTINCT f.* FROM frames f JOIN frame_objects o ON f.frame_index = o.frame_index WHERE 1=1"
            params = []

            if object_type:
                query += " AND o.object_type = ?"
                params.append(object_type)
            if vehicle_type:
                query += " AND o.vehicle_type = ?"
                params.append(vehicle_type)
            if color:
                query += " AND o.color = ?"
                params.append(color)
            if make_model:
                query += " AND o.make_model LIKE ?"
                params.append(f"%{make_model}%")
            if location:
                query += " AND o.location_name = ?"
                params.append(location)

            query += " ORDER BY f.timestamp LIMIT ?"
            params.append(limit)

            with self._get_db() as conn:
                rows = conn.execute(query, params).fetchall()

            return [self._row_to_frame(row) for row in rows]
        except Exception:
            return []

    def search_by_alert(
        self, severity: str | None = None, rule_name: str | None = None, limit: int = 100
    ) -> list[Alert]:
        """Search alerts by criteria."""
        try:
            query = "SELECT * FROM alerts WHERE 1=1"
            params = []

            if severity:
                query += " AND severity = ?"
                params.append(severity)
            if rule_name:
                query += " AND rule_name = ?"
                params.append(rule_name)

            query += " ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)

            with self._get_db() as conn:
                rows = conn.execute(query, params).fetchall()

            return [self._row_to_alert(row) for row in rows]
        except Exception:
            return []

    def semantic_search(self, query: str, limit: int = 10) -> list[SearchResult]:
        """Semantic search using vector embeddings."""
        try:
            query_embedding = self.embedder.encode(query).tolist()

            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=limit,
            )

            search_results = []
            if results["ids"]:
                for i, frame_id in enumerate(results["ids"][0]):
                    frame_index = int(frame_id.split("_")[1])
                    frame = self.get_frame(frame_index)
                    if frame:
                        score = 1 - results["distances"][0][i]  # Convert distance to similarity
                        search_results.append(
                            SearchResult(
                                frame=frame,
                                score=score,
                                match_type="semantic",
                            )
                        )

            return search_results
        except Exception:
            return []

    def get_frame(self, frame_index: int) -> VideoFrame | None:
        """Get a single frame by index."""
        with self._get_db() as conn:
            row = conn.execute(
                "SELECT * FROM frames WHERE frame_index = ?", (frame_index,)
            ).fetchone()

        if not row:
            return None

        return self._row_to_frame(row)

    def get_frames_for_object(self, object_id: str) -> list[VideoFrame]:
        """Get all frames containing a specific object."""
        try:
            with self._get_db() as conn:
                rows = conn.execute(
                    """
                    SELECT f.* FROM frames f
                    JOIN frame_objects o ON f.frame_index = o.frame_index
                    WHERE o.object_id = ?
                    ORDER BY f.timestamp
                    """,
                    (object_id,),
                ).fetchall()

            return [self._row_to_frame(row) for row in rows]
        except Exception:
            return []

    def get_object_timeline(self, object_id: str) -> list[dict]:
        """Get timeline of an object across frames."""
        try:
            with self._get_db() as conn:
                rows = conn.execute(
                    """
                    SELECT frame_index, timestamp, location_name, object_type, vehicle_type, color, make_model
                    FROM frame_objects
                    WHERE object_id = ?
                    ORDER BY frame_index
                    """,
                    (object_id,),
                ).fetchall()

            return [dict(row) for row in rows]
        except Exception:
            return []

    def get_statistics(self) -> dict[str, Any]:
        """Get index statistics."""
        try:
            with self._get_db() as conn:
                stats = {}
                stats["total_frames"] = conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
                stats["total_objects"] = conn.execute("SELECT COUNT(*) FROM frame_objects").fetchone()[0]
                stats["total_alerts"] = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]

                # Object type breakdown
                obj_types = conn.execute(
                    "SELECT object_type, COUNT(*) FROM frame_objects GROUP BY object_type"
                ).fetchall()
                stats["objects_by_type"] = {row[0]: row[1] for row in obj_types}

                # Location breakdown
                locations = conn.execute(
                    "SELECT location_name, COUNT(*) FROM frame_objects GROUP BY location_name"
                ).fetchall()
                stats["objects_by_location"] = {row[0]: row[1] for row in locations}

                # Alert severity breakdown
                alerts = conn.execute(
                    "SELECT severity, COUNT(*) FROM alerts GROUP BY severity"
                ).fetchall()
                stats["alerts_by_severity"] = {row[0]: row[1] for row in alerts}

                # Time range
                time_range = conn.execute(
                    "SELECT MIN(timestamp), MAX(timestamp) FROM frames"
                ).fetchone()
                stats["time_range"] = {"start": time_range[0] or "", "end": time_range[1] or ""}

            return stats
        except Exception:
            return {
                "total_frames": 0,
                "total_objects": 0,
                "total_alerts": 0,
                "objects_by_type": {},
                "objects_by_location": {},
                "alerts_by_severity": {},
                "time_range": {"start": "", "end": ""},
            }

    def _row_to_frame(self, row: sqlite3.Row) -> VideoFrame:
        """Convert database row to VideoFrame."""
        from .models import Telemetry

        telemetry = None
        if row["telemetry_json"]:
            t_data = json.loads(row["telemetry_json"])
            telemetry = Telemetry(
                timestamp=datetime.fromisoformat(t_data["timestamp"]),
                latitude=t_data["latitude"],
                longitude=t_data["longitude"],
                altitude_m=t_data["altitude_m"],
                heading_deg=t_data["heading_deg"],
                speed_mps=t_data["speed_mps"],
                battery_pct=t_data["battery_pct"],
                gimbal_pitch_deg=t_data["gimbal_pitch_deg"],
                gimbal_yaw_deg=t_data["gimbal_yaw_deg"],
            )

        # Get objects for this frame
        with self._get_db() as conn:
            obj_rows = conn.execute(
                "SELECT * FROM frame_objects WHERE frame_index = ?", (row["frame_index"],)
            ).fetchall()

        objects = []
        for obj_row in obj_rows:
            from .models import ObjectType, VehicleType

            obj = DetectedObject(
                object_id=obj_row["object_id"],
                object_type=ObjectType(obj_row["object_type"]),
                vehicle_type=VehicleType(obj_row["vehicle_type"]) if obj_row["vehicle_type"] else None,
                color=obj_row["color"],
                make_model=obj_row["make_model"],
                confidence=obj_row["confidence"],
                location_name=obj_row["location_name"],
                first_seen=datetime.fromisoformat(obj_row["first_seen"]),
                last_seen=datetime.fromisoformat(obj_row["last_seen"]),
                frame_indices=json.loads(obj_row["frame_indices"]),
                metadata=json.loads(obj_row["metadata_json"]) if obj_row["metadata_json"] else {},
            )
            objects.append(obj)

        return VideoFrame(
            frame_index=row["frame_index"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            description=row["description"],
            image_path=row["image_path"],
            telemetry=telemetry,
            detected_objects=objects,
        )

    def _row_to_alert(self, row: sqlite3.Row) -> Alert:
        """Convert database row to Alert."""
        from .models import AlertSeverity

        return Alert(
            alert_id=row["alert_id"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            severity=AlertSeverity(row["severity"]),
            title=row["title"],
            message=row["message"],
            location=row["location"],
            related_objects=json.loads(row["related_objects"]) if row["related_objects"] else [],
            rule_name=row["rule_name"],
            acknowledged=bool(row["acknowledged"]),
            metadata=json.loads(row["metadata_json"]) if row["metadata_json"] else {},
        )

    def clear_all(self) -> None:
        """Clear all indexed data (for testing)."""
        with self._get_db() as conn:
            conn.execute("DELETE FROM frames")
            conn.execute("DELETE FROM frame_objects")
            conn.execute("DELETE FROM alerts")

        # Clear ChromaDB
        self.chroma_client.delete_collection("frame_embeddings")
        self.collection = self.chroma_client.create_collection(
            name="frame_embeddings",
            metadata={"hnsw:space": "cosine"},
        )


def create_indexer(
    db_path: str | Path = "data/frames.db",
    chroma_path: str | Path = "data/chroma",
) -> FrameIndexer:
    """Factory function to create indexer."""
    return FrameIndexer(db_path, chroma_path)