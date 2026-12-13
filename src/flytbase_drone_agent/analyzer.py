"""Video frame analyzer and object detection."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from .models import (
    Alert,
    AlertRule,
    AlertSeverity,
    DEFAULT_ALERT_RULES,
    DetectedObject,
    ObjectType,
    TrackedObject,
    VehicleType,
    VideoFrame,
)


@dataclass
class AnalysisContext:
    """Context for frame analysis."""

    frame: VideoFrame
    tracked_objects: dict[str, TrackedObject]
    zone_dwell_times: dict[str, dict[str, float]]  # track_id -> zone -> seconds
    object_counts: dict[str, int]  # object_type -> count
    known_vehicles: set[str] = field(default_factory=set)
    alert_history: list[Alert] = field(default_factory=list)
    frame_index: int = 0


class FrameAnalyzer:
    """Analyzes video frames for objects and events."""

    def __init__(self, alert_rules: list[AlertRule] | None = None):
        self.alert_rules = alert_rules or DEFAULT_ALERT_RULES
        self.tracked_objects: dict[str, TrackedObject] = {}
        self.zone_dwell_times: dict[str, dict[str, float]] = {}
        self.object_counts: dict[str, int] = {}
        self.known_vehicles: set[str] = set()
        self.alert_history: list[Alert] = []
        self.last_alert_time: dict[str, datetime] = {}

        # Load known vehicles
        self._load_known_vehicles()

    def _load_known_vehicles(self):
        """Load known vehicle license plates."""
        from .simulator import KNOWN_VEHICLES
        self.known_vehicles = set(KNOWN_VEHICLES.keys())

    def analyze_frame(self, frame: VideoFrame) -> tuple[list[DetectedObject], list[Alert]]:
        """Analyze a single frame and return detected objects and alerts."""
        # Use detections from simulation (in real system, this would run detection model)
        detected_objects = frame.detected_objects

        # Update tracking
        self._update_tracking(detected_objects, frame.timestamp)

        # Update zone dwell times
        self._update_zone_dwell_times(frame.timestamp)

        # Update object counts
        self._update_object_counts(detected_objects)

        # Evaluate alert rules
        alerts = self._evaluate_alert_rules(frame, detected_objects)

        return detected_objects, alerts

    def _update_tracking(self, detected_objects: list[DetectedObject], timestamp: datetime):
        """Update object tracking across frames."""
        # Simple tracking: match by object_id (in real system, use IoU/appearance matching)
        for obj in detected_objects:
            if obj.object_id in self.tracked_objects:
                track = self.tracked_objects[obj.object_id]
                track.frame_history.append(obj.frame_indices[-1] if obj.frame_indices else 0)
                track.total_detections += 1
                track.object = obj  # Update with latest detection
                track.zone_visits[obj.location_name or "unknown"] = (
                    track.zone_visits.get(obj.location_name or "unknown", 0) + 1
                )
            else:
                # New track
                track = TrackedObject(
                    track_id=obj.object_id,
                    object=obj,
                    frame_history=[obj.frame_indices[-1] if obj.frame_indices else 0],
                    total_detections=1,
                    entry_time=timestamp,
                    zone_visits={obj.location_name or "unknown": 1},
                )
                self.tracked_objects[obj.object_id] = track

        # Mark inactive tracks
        current_ids = {obj.object_id for obj in detected_objects}
        for track_id, track in self.tracked_objects.items():
            if track_id not in current_ids and track.is_active:
                track.is_active = False
                track.exit_time = timestamp

    def _update_zone_dwell_times(self, timestamp: datetime):
        """Update how long objects have been in each zone."""
        for track_id, track in self.tracked_objects.items():
            if not track.is_active:
                continue
            zone = track.object.location_name or "unknown"
            if track_id not in self.zone_dwell_times:
                self.zone_dwell_times[track_id] = {}
            # Increment by approximate frame interval (10 seconds)
            self.zone_dwell_times[track_id][zone] = (
                self.zone_dwell_times[track_id].get(zone, 0) + 10
            )

    def _update_object_counts(self, detected_objects: list[DetectedObject]):
        """Update running counts of object types."""
        for obj in detected_objects:
            key = obj.object_type.value
            if obj.object_type == ObjectType.VEHICLE and obj.vehicle_type:
                key = f"{obj.vehicle_type.value}"
            self.object_counts[key] = self.object_counts.get(key, 0) + 1

    def _evaluate_alert_rules(
        self, frame: VideoFrame, detected_objects: list[DetectedObject]
    ) -> list[Alert]:
        """Evaluate all alert rules against current frame."""
        alerts = []
        hour = frame.timestamp.hour

        for rule in self.alert_rules:
            if not rule.enabled:
                continue

            # Check cooldown
            last_alert = self.last_alert_time.get(rule.name)
            if last_alert and (frame.timestamp - last_alert).total_seconds() < rule.cooldown_seconds:
                continue

            # Evaluate condition for each object
            for obj in detected_objects:
                if self._check_condition(rule, obj, frame, hour):
                    alert = Alert(
                        severity=rule.severity,
                        title=rule.name.replace("_", " ").title(),
                        message=rule.description,
                        location=obj.location_name,
                        related_objects=[obj.object_id],
                        rule_name=rule.name,
                        metadata={
                            "object_description": obj.description(),
                            "frame_index": frame.frame_index,
                            "timestamp": frame.timestamp.isoformat(),
                        },
                    )
                    alerts.append(alert)
                    self.last_alert_time[rule.name] = frame.timestamp
                    self.alert_history.append(alert)
                    break  # One alert per rule per frame

        return alerts

    def _check_condition(
        self, rule: AlertRule, obj: DetectedObject, frame: VideoFrame, hour: int
    ) -> bool:
        """Check if alert condition is met."""
        # Build evaluation context
        track = self.tracked_objects.get(obj.object_id)
        zone = obj.location_name or "unknown"
        dwell_time = self.zone_dwell_times.get(obj.object_id, {}).get(zone, 0)

        # Check if known vehicle
        known_vehicle = False
        if obj.object_type == ObjectType.VEHICLE:
            plate = obj.metadata.get("license_plate")
            if plate and plate in self.known_vehicles:
                known_vehicle = True

        # Estimate speed (simplified)
        speed_kmh = 0
        if track and len(track.frame_history) > 1:
            # Very rough estimate
            speed_kmh = track.object.metadata.get("estimated_speed_kmh", 0)

        context = {
            "hour": hour,
            "object_type": obj.object_type.value,
            "vehicle_type": obj.vehicle_type.value if obj.vehicle_type else None,
            "zone": zone,
            "zone_dwell_time": dwell_time,
            "known_vehicle": known_vehicle,
            "distance_m": 100,  # Placeholder
            "speed_kmh": speed_kmh,
            "stationary_time": dwell_time,
        }

        try:
            # Evaluate condition safely
            return eval(rule.condition, {"__builtins__": {}}, context)
        except Exception:
            return False

    def get_summary(self) -> dict[str, Any]:
        """Get analysis summary."""
        active_tracks = [t for t in self.tracked_objects.values() if t.is_active]
        return {
            "total_frames_analyzed": max((t.frame_history[-1] for t in self.tracked_objects.values()), default=0),
            "total_objects_tracked": len(self.tracked_objects),
            "active_objects": len(active_tracks),
            "object_counts": self.object_counts.copy(),
            "total_alerts": len(self.alert_history),
            "alerts_by_severity": {
                sev.value: sum(1 for a in self.alert_history if a.severity == sev)
                for sev in AlertSeverity
            },
            "tracked_objects": [t.summary() for t in self.tracked_objects.values()],
        }


class VisionAnalyzer:
    """Analyzes actual images using vision models (optional)."""

    def __init__(self, use_clip: bool = True):
        self.use_clip = use_clip
        self._model = None
        self._processor = None
        self._device = "cpu"

    def _load_model(self):
        """Lazy load CLIP model."""
        if self._model is not None:
            return

        try:
            import torch
            from transformers import CLIPProcessor, CLIPModel

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self._device)
            self._processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        except Exception as e:
            print(f"Warning: Could not load CLIP model: {e}")
            self.use_clip = False

    def analyze_image(self, image_path: str, candidate_labels: list[str]) -> dict[str, float]:
        """Analyze image with CLIP and return label probabilities."""
        if not self.use_clip:
            return {}

        self._load_model()
        if self._model is None:
            return {}

        try:
            from PIL import Image
            import torch

            image = Image.open(image_path).convert("RGB")
            inputs = self._processor(
                text=candidate_labels, images=image, return_tensors="pt", padding=True
            ).to(self._device)

            with torch.no_grad():
                outputs = self._model(**inputs)
                logits_per_image = outputs.logits_per_image
                probs = logits_per_image.softmax(dim=1)

            return {label: float(prob) for label, prob in zip(candidate_labels, probs[0])}
        except Exception as e:
            print(f"Error analyzing image: {e}")
            return {}

    def detect_objects(self, image_path: str) -> list[DetectedObject]:
        """Detect objects in image (placeholder for real detection model)."""
        # In a real system, this would run YOLO, Detectron2, or similar
        # For now, return empty - we rely on simulation detections
        return []


def create_analyzer(alert_rules: list[AlertRule] | None = None) -> FrameAnalyzer:
    """Factory function to create analyzer."""
    return FrameAnalyzer(alert_rules)