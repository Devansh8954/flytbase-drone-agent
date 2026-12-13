"""Core data models for the Drone Security Analyst Agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class AlertSeverity(str, Enum):
    """Alert severity levels."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class ObjectType(str, Enum):
    """Types of objects the agent can detect."""

    PERSON = "person"
    VEHICLE = "vehicle"
    DRONE = "drone"
    ANIMAL = "animal"
    PACKAGE = "package"
    UNKNOWN = "unknown"


class VehicleType(str, Enum):
    """Vehicle subtypes."""

    CAR = "car"
    TRUCK = "truck"
    VAN = "van"
    MOTORCYCLE = "motorcycle"
    BICYCLE = "bicycle"
    UNKNOWN = "unknown"


@dataclass
class Telemetry:
    """Drone telemetry data."""

    timestamp: datetime
    latitude: float
    longitude: float
    altitude_m: float
    heading_deg: float
    speed_mps: float
    battery_pct: float
    gimbal_pitch_deg: float
    gimbal_yaw_deg: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "latitude": self.latitude,
            "longitude": self.longitude,
            "altitude_m": self.altitude_m,
            "heading_deg": self.heading_deg,
            "speed_mps": self.speed_mps,
            "battery_pct": self.battery_pct,
            "gimbal_pitch_deg": self.gimbal_pitch_deg,
            "gimbal_yaw_deg": self.gimbal_yaw_deg,
        }


@dataclass
class DetectedObject:
    """An object detected in a video frame."""

    object_id: str = field(default_factory=lambda: str(uuid4())[:8])
    object_type: ObjectType = ObjectType.UNKNOWN
    vehicle_type: VehicleType | None = None
    color: str | None = None
    make_model: str | None = None
    confidence: float = 0.0
    bbox: tuple[float, float, float, float] | None = None  # x, y, w, h normalized
    location_name: str | None = None  # e.g., "main_gate", "garage"
    first_seen: datetime = field(default_factory=datetime.now)
    last_seen: datetime = field(default_factory=datetime.now)
    frame_indices: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def description(self) -> str:
        """Generate a human-readable description."""
        parts = []
        if self.vehicle_type and self.vehicle_type != VehicleType.UNKNOWN:
            parts.append(self.vehicle_type.value)
        elif self.object_type != ObjectType.UNKNOWN:
            parts.append(self.object_type.value)

        if self.color:
            parts.insert(0, self.color)

        if self.make_model:
            parts.append(self.make_model)

        base = " ".join(parts) if parts else "Unknown object"
        loc = f" at {self.location_name}" if self.location_name else ""
        return f"{base}{loc}"


@dataclass
class VideoFrame:
    """A single video frame with metadata."""

    frame_index: int
    timestamp: datetime
    description: str  # Text description for simulation
    image_path: str | None = None  # Path to actual image if available
    telemetry: Telemetry | None = None
    detected_objects: list[DetectedObject] = field(default_factory=list)
    raw_detections: list[dict] = field(default_factory=list)  # Raw model output

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp": self.timestamp.isoformat(),
            "description": self.description,
            "image_path": self.image_path,
            "telemetry": self.telemetry.to_dict() if self.telemetry else None,
            "detected_objects": [
                {
                    "object_id": obj.object_id,
                    "object_type": obj.object_type.value,
                    "vehicle_type": obj.vehicle_type.value if obj.vehicle_type else None,
                    "color": obj.color,
                    "make_model": obj.make_model,
                    "confidence": obj.confidence,
                    "location_name": obj.location_name,
                    "first_seen": obj.first_seen.isoformat(),
                    "last_seen": obj.last_seen.isoformat(),
                    "frame_indices": obj.frame_indices,
                }
                for obj in self.detected_objects
            ],
        }


@dataclass
class Alert:
    """Security/safety alert."""

    alert_id: str = field(default_factory=lambda: str(uuid4())[:8])
    timestamp: datetime = field(default_factory=datetime.now)
    severity: AlertSeverity = AlertSeverity.INFO
    title: str = ""
    message: str = ""
    location: str | None = None
    related_objects: list[str] = field(default_factory=list)  # object_ids
    rule_name: str = ""
    acknowledged: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "timestamp": self.timestamp.isoformat(),
            "severity": self.severity.value,
            "title": self.title,
            "message": self.message,
            "location": self.location,
            "related_objects": self.related_objects,
            "rule_name": self.rule_name,
            "acknowledged": self.acknowledged,
            "metadata": self.metadata,
        }


@dataclass
class TrackedObject:
    """An object tracked across multiple frames."""

    track_id: str
    object: DetectedObject
    frame_history: list[int] = field(default_factory=list)
    total_detections: int = 0
    entry_time: datetime | None = None
    exit_time: datetime | None = None
    is_active: bool = True
    zone_visits: dict[str, int] = field(default_factory=dict)  # zone -> count

    def summary(self) -> str:
        """Generate a summary of this tracked object."""
        duration = ""
        if self.entry_time and self.exit_time:
            delta = self.exit_time - self.entry_time
            duration = f", duration: {delta.total_seconds():.0f}s"
        elif self.entry_time:
            duration = f", since: {self.entry_time.strftime('%H:%M:%S')}"

        zones = ", ".join(f"{z}: {c}" for z, c in self.zone_visits.items())
        zone_str = f" | Zones: {zones}" if zones else ""

        return f"{self.object.description()} | Detections: {self.total_detections}{duration}{zone_str}"


class AlertRule(BaseModel):
    """Configuration for an alert rule."""

    name: str
    description: str
    severity: AlertSeverity
    enabled: bool = True
    # Rule logic: evaluated as Python expression with context
    condition: str  # e.g., "hour < 6 and object_type == 'person' and zone == 'main_gate'"
    cooldown_seconds: int = 60  # Minimum time between same alerts


# Default alert rules
DEFAULT_ALERT_RULES: list[AlertRule] = [
    AlertRule(
        name="loitering_person_night",
        description="Person detected in restricted zone during night hours",
        severity=AlertSeverity.CRITICAL,
        condition="hour < 6 or hour > 22 and object_type == 'person' and zone in ['main_gate', 'back_entrance', 'loading_dock']",
        cooldown_seconds=300,
    ),
    AlertRule(
        name="unauthorized_vehicle",
        description="Unknown vehicle entering property",
        severity=AlertSeverity.WARNING,
        condition="object_type == 'vehicle' and not known_vehicle and zone in ['main_gate', 'back_entrance']",
        cooldown_seconds=600,
    ),
    AlertRule(
        name="drone_near_property",
        description="Unauthorized drone detected near property",
        severity=AlertSeverity.CRITICAL,
        condition="object_type == 'drone' and distance_m < 50",
        cooldown_seconds=60,
    ),
    AlertRule(
        name="person_loitering",
        description="Person staying in same zone for extended period",
        severity=AlertSeverity.WARNING,
        condition="object_type == 'person' and zone_dwell_time > 300",
        cooldown_seconds=600,
    ),
    AlertRule(
        name="package_left_unattended",
        description="Package left unattended in public area",
        severity=AlertSeverity.INFO,
        condition="object_type == 'package' and zone in ['main_gate', 'lobby'] and stationary_time > 600",
        cooldown_seconds=1800,
    ),
    AlertRule(
        name="vehicle_speeding",
        description="Vehicle exceeding speed limit on property",
        severity=AlertSeverity.WARNING,
        condition="object_type == 'vehicle' and speed_kmh > 20",
        cooldown_seconds=60,
    ),
]