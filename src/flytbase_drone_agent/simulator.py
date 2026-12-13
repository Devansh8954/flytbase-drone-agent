"""Simulator for drone telemetry and video frames."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import (
    DetectedObject,
    ObjectType,
    Telemetry,
    VehicleType,
    VideoFrame,
)


@dataclass
class PropertyZone:
    """A zone within the property."""

    name: str
    center_lat: float
    center_lon: float
    radius_m: float
    description: str = ""


# Property layout for simulation
PROPERTY_ZONES = [
    PropertyZone("main_gate", 37.7749, -122.4194, 30, "Main entrance gate"),
    PropertyZone("garage", 37.7751, -122.4192, 20, "Parking garage"),
    PropertyZone("back_entrance", 37.7747, -122.4196, 25, "Back service entrance"),
    PropertyZone("loading_dock", 37.7753, -122.4190, 30, "Loading dock area"),
    PropertyZone("perimeter_north", 37.7755, -122.4194, 40, "North perimeter fence"),
    PropertyZone("perimeter_south", 37.7743, -122.4194, 40, "South perimeter fence"),
    PropertyZone("lobby", 37.7750, -122.4193, 15, "Building lobby entrance"),
]

# Known vehicles (license plate -> description)
KNOWN_VEHICLES = {
    "ABC1234": {"color": "blue", "make_model": "Ford F150", "type": VehicleType.TRUCK},
    "XYZ7890": {"color": "white", "make_model": "Tesla Model 3", "type": VehicleType.CAR},
    "DEF4567": {"color": "black", "make_model": "Honda Civic", "type": VehicleType.CAR},
    "GHI1111": {"color": "red", "make_model": "Chevrolet Silverado", "type": VehicleType.TRUCK},
}

# Object templates for generation
VEHICLE_TEMPLATES = [
    {"color": "blue", "make_model": "Ford F150", "type": VehicleType.TRUCK},
    {"color": "white", "make_model": "Tesla Model 3", "type": VehicleType.CAR},
    {"color": "black", "make_model": "Honda Civic", "type": VehicleType.CAR},
    {"color": "red", "make_model": "Chevrolet Silverado", "type": VehicleType.TRUCK},
    {"color": "silver", "make_model": "Toyota Camry", "type": VehicleType.CAR},
    {"color": "gray", "make_model": "Ford Transit", "type": VehicleType.VAN},
    {"color": "yellow", "make_model": "School Bus", "type": VehicleType.VAN},
    {"color": "green", "make_model": "Jeep Wrangler", "type": VehicleType.CAR},
]

PERSON_TEMPLATES = [
    {"color": "dark", "description": "person in dark clothing"},
    {"color": "light", "description": "person in light clothing"},
    {"color": "orange", "description": "worker in high-vis vest"},
    {"color": "blue", "description": "security guard in uniform"},
]


class TelemetrySimulator:
    """Simulates drone telemetry data."""

    def __init__(
        self,
        base_lat: float = 37.7749,
        base_lon: float = -122.4194,
        base_alt: float = 50.0,
        patrol_radius: float = 100.0,
    ):
        self.base_lat = base_lat
        self.base_lon = base_lon
        self.base_alt = base_alt
        self.patrol_radius = patrol_radius
        self.current_angle = 0.0
        self.current_alt = base_alt

    def next_telemetry(self, timestamp: datetime, frame_index: int) -> Telemetry:
        """Generate next telemetry reading."""
        # Circular patrol pattern with some noise
        self.current_angle += 15 + random.uniform(-5, 5)  # degrees per frame
        if self.current_angle >= 360:
            self.current_angle -= 360

        # Convert to lat/lon offset (approximate)
        angle_rad = np.radians(self.current_angle)
        lat_offset = (self.patrol_radius / 111000) * np.cos(angle_rad)
        lon_offset = (self.patrol_radius / 111000) * np.sin(angle_rad) / np.cos(
            np.radians(self.base_lat)
        )

        # Altitude varies slightly
        self.current_alt += random.uniform(-2, 2)
        self.current_alt = np.clip(self.current_alt, 30, 80)

        # Heading follows patrol
        heading = (self.current_angle + 90) % 360

        return Telemetry(
            timestamp=timestamp,
            latitude=self.base_lat + lat_offset + random.uniform(-0.0001, 0.0001),
            longitude=self.base_lon + lon_offset + random.uniform(-0.0001, 0.0001),
            altitude_m=round(self.current_alt, 1),
            heading_deg=round(heading, 1),
            speed_mps=round(random.uniform(3, 8), 1),
            battery_pct=round(max(100 - frame_index * 0.1, 20), 1),
            gimbal_pitch_deg=round(random.uniform(-45, -10), 1),
            gimbal_yaw_deg=round(heading + random.uniform(-10, 10), 1),
        )


class VideoFrameSimulator:
    """Simulates video frames with text descriptions and optional images."""

    def __init__(
        self,
        output_dir: str | Path = "data/frames",
        generate_images: bool = True,
        image_size: tuple[int, int] = (640, 480),
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.generate_images = generate_images
        self.image_size = image_size
        self.frame_index = 0
        self.active_objects: dict[str, DetectedObject] = {}
        self.object_counter = 0
        self.scenario_object_ids: dict[int, str] = {}  # scenario_index -> object_id

        # Scenario timeline: (start_frame, end_frame, zone, object_template, behavior)
        self.scenarios = [
            # Blue Ford F150 enters at main gate, goes to garage
            (5, 25, "main_gate", VEHICLE_TEMPLATES[0], "enter_park"),
            # Person walking at back entrance at night
            (50, 70, "back_entrance", PERSON_TEMPLATES[0], "loiter"),
            # White Tesla at garage
            (30, 45, "garage", VEHICLE_TEMPLATES[1], "park"),
            # Unknown truck at loading dock
            (80, 100, "loading_dock", VEHICLE_TEMPLATES[3], "deliver"),
            # Person at main gate at midnight
            (120, 140, "main_gate", PERSON_TEMPLATES[0], "loiter"),
            # Package left at lobby
            (150, 180, "lobby", {"type": "package", "description": "brown cardboard box"}, "stationary"),
            # Drone flyover
            (200, 210, "perimeter_north", {"type": "drone", "description": "quadcopter drone"}, "flyover"),
        ]

    def _get_zone(self, name: str) -> PropertyZone | None:
        for zone in PROPERTY_ZONES:
            if zone.name == name:
                return zone
        return None

    def _generate_description(self, objects: list[DetectedObject], zone: PropertyZone | None) -> str:
        """Generate text description of frame."""
        if not objects:
            return f"Frame {self.frame_index}: Empty view of {zone.name if zone else 'property'}"

        parts = [f"Frame {self.frame_index}:"]
        for obj in objects:
            parts.append(obj.description())

        zone_str = f" at {zone.name}" if zone else ""
        return " | ".join(parts) + zone_str

    def _create_synthetic_image(
        self, objects: list[DetectedObject], zone: PropertyZone | None, timestamp: datetime
    ) -> str:
        """Create a synthetic image with rendered objects."""
        img = Image.new("RGB", self.image_size, color=(40, 50, 60))
        draw = ImageDraw.Draw(img)

        # Draw zone indicator
        if zone:
            draw.rectangle([10, 10, 300, 40], fill=(0, 0, 0, 180))
            draw.text((15, 15), f"Zone: {zone.name}", fill=(255, 255, 255))

        # Draw timestamp
        draw.text((15, 45), timestamp.strftime("%H:%M:%S"), fill=(200, 200, 200))

        # Draw objects as simple shapes
        for i, obj in enumerate(objects):
            x = 100 + (i * 150) % 400
            y = 150 + (i * 80) % 200

            if obj.object_type == ObjectType.VEHICLE:
                # Draw vehicle as rectangle
                color_map = {
                    "blue": (0, 100, 255),
                    "white": (255, 255, 255),
                    "black": (50, 50, 50),
                    "red": (255, 50, 50),
                    "silver": (192, 192, 192),
                    "gray": (128, 128, 128),
                    "yellow": (255, 255, 0),
                    "green": (50, 200, 50),
                }
                color = color_map.get(obj.color, (200, 200, 200))
                draw.rectangle([x, y, x + 80, y + 40], fill=color, outline=(255, 255, 255))
                if obj.make_model:
                    draw.text((x + 5, y + 5), obj.make_model[:10], fill=(0, 0, 0))

            elif obj.object_type == ObjectType.PERSON:
                # Draw person as circle + rectangle
                draw.ellipse([x + 25, y, x + 45, y + 20], fill=(200, 180, 160))
                draw.rectangle([x + 20, y + 20, x + 50, y + 60], fill=(obj.color or "blue"))

            elif obj.object_type == ObjectType.DRONE:
                draw.polygon(
                    [(x + 30, y), (x + 50, y + 20), (x + 30, y + 40), (x + 10, y + 20)],
                    fill=(100, 100, 100),
                )

            # Label
            draw.text((x, y - 20), obj.description()[:30], fill=(255, 255, 255))

        # Save image
        filename = f"frame_{self.frame_index:04d}.jpg"
        filepath = self.output_dir / filename
        img.save(filepath, quality=85)
        return str(filepath)

    def next_frame(self, timestamp: datetime, telemetry: Telemetry) -> VideoFrame:
        """Generate next video frame with detections."""
        self.frame_index += 1

        # Determine which zone we're looking at based on telemetry
        current_zone = None
        min_dist = float("inf")
        for zone in PROPERTY_ZONES:
            # Simple distance check
            dlat = telemetry.latitude - zone.center_lat
            dlon = telemetry.longitude - zone.center_lon
            dist = np.sqrt(dlat**2 + dlon**2) * 111000  # rough meters
            if dist < min_dist:
                min_dist = dist
                current_zone = zone

        # Check active scenarios
        active_objects = []
        scenario_object_ids = set()
        for scenario_idx, (start, end, zone_name, template, behavior) in enumerate(self.scenarios):
            if start <= self.frame_index <= end:
                zone = self._get_zone(zone_name)
                if zone:
                    obj = self._create_object_from_template(template, zone, self.frame_index, behavior, scenario_idx)
                    active_objects.append(obj)
                    scenario_object_ids.add(obj.object_id)

        # Also keep some persistent objects (not from current scenarios)
        for obj_id, obj in list(self.active_objects.items()):
            if obj.last_seen < timestamp - timedelta(seconds=10):
                # Object left
                del self.active_objects[obj_id]
            elif obj_id not in scenario_object_ids:
                # Only add if not already in current scenarios
                active_objects.append(obj)

        # Update active objects
        for obj in active_objects:
            obj.last_seen = timestamp
            obj.frame_indices.append(self.frame_index)
            self.active_objects[obj.object_id] = obj

        # Generate description
        description = self._generate_description(active_objects, current_zone)

        # Generate image if enabled
        image_path = None
        if self.generate_images:
            image_path = self._create_synthetic_image(active_objects, current_zone, timestamp)

        return VideoFrame(
            frame_index=self.frame_index,
            timestamp=timestamp,
            description=description,
            image_path=image_path,
            telemetry=telemetry,
            detected_objects=active_objects.copy(),
        )

    def _create_object_from_template(
        self, template: dict, zone: PropertyZone, frame_index: int, behavior: str, scenario_idx: int
    ) -> DetectedObject:
        """Create a detected object from template with stable ID per scenario."""
        # Use stable object ID per scenario
        if scenario_idx not in self.scenario_object_ids:
            self.object_counter += 1
            self.scenario_object_ids[scenario_idx] = self._generate_object_id(template, self.object_counter)

        object_id = self.scenario_object_ids[scenario_idx]

        if template.get("type") == "drone":
            return DetectedObject(
                object_id=object_id,
                object_type=ObjectType.DRONE,
                confidence=0.95,
                location_name=zone.name,
                metadata={"behavior": behavior, "description": template.get("description")},
            )

        if template.get("type") == "package":
            return DetectedObject(
                object_id=object_id,
                object_type=ObjectType.PACKAGE,
                confidence=0.85,
                location_name=zone.name,
                metadata={"behavior": behavior, "description": template.get("description")},
            )

        if "make_model" in template:  # Vehicle
            obj = DetectedObject(
                object_id=object_id,
                object_type=ObjectType.VEHICLE,
                vehicle_type=template["type"],
                color=template["color"],
                make_model=template["make_model"],
                confidence=random.uniform(0.8, 0.98),
                location_name=zone.name,
                metadata={"behavior": behavior},
            )
            # Check if known vehicle
            for plate, info in KNOWN_VEHICLES.items():
                if info["make_model"] == template["make_model"] and info["color"] == template["color"]:
                    obj.metadata["license_plate"] = plate
                    obj.metadata["known"] = True
                    break
            return obj

        # Person
        return DetectedObject(
            object_id=object_id,
            object_type=ObjectType.PERSON,
            confidence=random.uniform(0.75, 0.95),
            location_name=zone.name,
            metadata={"behavior": behavior, "clothing": template.get("color")},
        )

    def _generate_object_id(self, template: dict, counter: int) -> str:
        """Generate a stable object ID based on template type."""
        if template.get("type") == "drone":
            return f"drone_{counter}"
        if template.get("type") == "package":
            return f"package_{counter}"
        if "make_model" in template:
            return f"vehicle_{counter}"
        return f"person_{counter}"

    def reset(self):
        """Reset simulator state."""
        self.frame_index = 0
        self.active_objects.clear()
        self.object_counter = 0


def generate_scenario_frames(
    num_frames: int = 250,
    interval_seconds: int = 10,
    start_time: datetime | None = None,
    generate_images: bool = True,
) -> list[VideoFrame]:
    """Generate a complete scenario of frames."""
    if start_time is None:
        start_time = datetime.now().replace(hour=6, minute=0, second=0, microsecond=0)

    telemetry_sim = TelemetrySimulator()
    frame_sim = VideoFrameSimulator(generate_images=generate_images)

    frames = []
    current_time = start_time

    for i in range(num_frames):
        telemetry = telemetry_sim.next_telemetry(current_time, i)
        frame = frame_sim.next_frame(current_time, telemetry)
        frames.append(frame)
        current_time += timedelta(seconds=interval_seconds)

    return frames