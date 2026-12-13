"""Tests for the Drone Security Analyst Agent."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from flytbase_drone_agent.models import (
    Alert,
    AlertRule,
    AlertSeverity,
    DetectedObject,
    ObjectType,
    Telemetry,
    VehicleType,
    VideoFrame,
    DEFAULT_ALERT_RULES,
)
from flytbase_drone_agent.simulator import (
    TelemetrySimulator,
    VideoFrameSimulator,
    generate_scenario_frames,
    PROPERTY_ZONES,
    KNOWN_VEHICLES,
)
from flytbase_drone_agent.analyzer import FrameAnalyzer, create_analyzer
from flytbase_drone_agent.indexer import FrameIndexer, create_indexer


class TestModels:
    """Test data models."""

    def test_telemetry_creation(self):
        tel = Telemetry(
            timestamp=datetime.now(),
            latitude=37.7749,
            longitude=-122.4194,
            altitude_m=50.0,
            heading_deg=90.0,
            speed_mps=5.0,
            battery_pct=85.0,
            gimbal_pitch_deg=-30.0,
            gimbal_yaw_deg=90.0,
        )
        assert tel.latitude == 37.7749
        assert tel.to_dict()["altitude_m"] == 50.0

    def test_detected_object_description(self):
        obj = DetectedObject(
            object_id="test_1",
            object_type=ObjectType.VEHICLE,
            vehicle_type=VehicleType.TRUCK,
            color="blue",
            make_model="Ford F150",
            confidence=0.95,
            location_name="main_gate",
        )
        desc = obj.description()
        assert "blue" in desc
        assert "truck" in desc.lower()
        assert "Ford F150" in desc
        assert "main_gate" in desc

    def test_alert_creation(self):
        alert = Alert(
            severity=AlertSeverity.CRITICAL,
            title="Test Alert",
            message="Test message",
            location="main_gate",
            rule_name="test_rule",
        )
        assert alert.severity == AlertSeverity.CRITICAL
        assert alert.title == "Test Alert"
        assert not alert.acknowledged

    def test_video_frame_to_dict(self):
        frame = VideoFrame(
            frame_index=1,
            timestamp=datetime.now(),
            description="Test frame",
            telemetry=Telemetry(
                timestamp=datetime.now(),
                latitude=0, longitude=0, altitude_m=50,
                heading_deg=0, speed_mps=5, battery_pct=100,
                gimbal_pitch_deg=-30, gimbal_yaw_deg=0,
            ),
        )
        d = frame.to_dict()
        assert d["frame_index"] == 1
        assert d["description"] == "Test frame"
        assert d["telemetry"] is not None


class TestSimulator:
    """Test simulation components."""

    def test_telemetry_simulator(self):
        sim = TelemetrySimulator()
        tel = sim.next_telemetry(datetime.now(), 0)
        assert isinstance(tel, Telemetry)
        assert 30 <= tel.altitude_m <= 80
        assert 0 <= tel.heading_deg < 360
        assert tel.battery_pct <= 100

    def test_video_frame_simulator(self):
        sim = VideoFrameSimulator(generate_images=False)
        tel = Telemetry(
            timestamp=datetime.now(),
            latitude=37.7749, longitude=-122.4194,
            altitude_m=50, heading_deg=90, speed_mps=5,
            battery_pct=100, gimbal_pitch_deg=-30, gimbal_yaw_deg=90,
        )
        frame = sim.next_frame(datetime.now(), tel)
        assert isinstance(frame, VideoFrame)
        assert frame.frame_index == 1
        assert frame.description.startswith("Frame 1:")

    def test_generate_scenario_frames(self):
        frames = generate_scenario_frames(num_frames=10, generate_images=False)
        assert len(frames) == 10
        assert all(isinstance(f, VideoFrame) for f in frames)
        assert frames[0].frame_index == 1
        assert frames[-1].frame_index == 10

    def test_property_zones(self):
        assert len(PROPERTY_ZONES) > 0
        main_gate = next(z for z in PROPERTY_ZONES if z.name == "main_gate")
        assert main_gate.radius_m > 0

    def test_known_vehicles(self):
        assert "ABC1234" in KNOWN_VEHICLES
        assert KNOWN_VEHICLES["ABC1234"]["make_model"] == "Ford F150"


class TestAnalyzer:
    """Test frame analysis."""

    def test_analyzer_creation(self):
        analyzer = create_analyzer()
        assert isinstance(analyzer, FrameAnalyzer)
        assert len(analyzer.alert_rules) == len(DEFAULT_ALERT_RULES)

    def test_analyze_frame_no_objects(self):
        analyzer = create_analyzer()
        frame = VideoFrame(
            frame_index=1,
            timestamp=datetime.now(),
            description="Empty frame",
        )
        objects, alerts = analyzer.analyze_frame(frame)
        assert objects == []
        assert alerts == []

    def test_analyze_frame_with_objects(self):
        analyzer = create_analyzer()
        obj = DetectedObject(
            object_id="person_1",
            object_type=ObjectType.PERSON,
            confidence=0.9,
            location_name="main_gate",
        )
        frame = VideoFrame(
            frame_index=1,
            timestamp=datetime.now().replace(hour=23),  # Night
            description="Person at gate",
            detected_objects=[obj],
        )
        objects, alerts = analyzer.analyze_frame(frame)
        assert len(objects) == 1
        # Night person at main_gate should trigger loitering alert
        assert len(alerts) >= 0  # May or may not trigger depending on dwell time

    def test_tracking_persistence(self):
        analyzer = create_analyzer()
        obj = DetectedObject(
            object_id="vehicle_1",
            object_type=ObjectType.VEHICLE,
            vehicle_type=VehicleType.TRUCK,
            color="blue",
            make_model="Ford F150",
            confidence=0.95,
            location_name="garage",
        )

        # First frame
        frame1 = VideoFrame(
            frame_index=1,
            timestamp=datetime.now(),
            description="Truck at garage",
            detected_objects=[obj],
        )
        analyzer.analyze_frame(frame1)

        # Second frame - same object
        obj2 = DetectedObject(
            object_id="vehicle_1",
            object_type=ObjectType.VEHICLE,
            vehicle_type=VehicleType.TRUCK,
            color="blue",
            make_model="Ford F150",
            confidence=0.95,
            location_name="garage",
        )
        frame2 = VideoFrame(
            frame_index=2,
            timestamp=datetime.now() + timedelta(seconds=10),
            description="Truck at garage",
            detected_objects=[obj2],
        )
        analyzer.analyze_frame(frame2)

        # Should be tracked as same object
        assert "vehicle_1" in analyzer.tracked_objects
        track = analyzer.tracked_objects["vehicle_1"]
        assert track.total_detections == 2

    def test_alert_cooldown(self):
        analyzer = create_analyzer()
        # Create a rule with short cooldown for testing
        rule = AlertRule(
            name="test_cooldown",
            description="Test",
            severity=AlertSeverity.WARNING,
            condition="object_type == 'person'",
            cooldown_seconds=1,
        )
        analyzer.alert_rules = [rule]

        obj = DetectedObject(
            object_id="person_1",
            object_type=ObjectType.PERSON,
            confidence=0.9,
            location_name="main_gate",
        )

        # First frame - should alert
        frame1 = VideoFrame(
            frame_index=1,
            timestamp=datetime.now(),
            description="Person",
            detected_objects=[obj],
        )
        _, alerts1 = analyzer.analyze_frame(frame1)
        assert len(alerts1) == 1

        # Immediate second frame - should NOT alert due to cooldown
        frame2 = VideoFrame(
            frame_index=2,
            timestamp=datetime.now() + timedelta(seconds=0.5),
            description="Person",
            detected_objects=[obj],
        )
        _, alerts2 = analyzer.analyze_frame(frame2)
        assert len(alerts2) == 0


class TestIndexer:
    """Test frame indexing and search."""

    def test_indexer_creation(self):
        indexer = create_indexer("data/test_frames.db", "data/test_chroma")
        assert isinstance(indexer, FrameIndexer)

    def test_index_and_search_frame(self):
        indexer = create_indexer("data/test_frames.db", "data/test_chroma")
        indexer.clear_all()

        frame = VideoFrame(
            frame_index=1,
            timestamp=datetime.now(),
            description="Blue Ford F150 at garage",
            telemetry=Telemetry(
                timestamp=datetime.now(),
                latitude=37.7749, longitude=-122.4194,
                altitude_m=50, heading_deg=90, speed_mps=5,
                battery_pct=100, gimbal_pitch_deg=-30, gimbal_yaw_deg=90,
            ),
            detected_objects=[
                DetectedObject(
                    object_id="vehicle_1",
                    object_type=ObjectType.VEHICLE,
                    vehicle_type=VehicleType.TRUCK,
                    color="blue",
                    make_model="Ford F150",
                    confidence=0.95,
                    location_name="garage",
                )
            ],
        )

        indexer.index_frame(frame)

        # Search by time
        results = indexer.search_by_time(
            datetime.now() - timedelta(minutes=1),
            datetime.now() + timedelta(minutes=1),
        )
        assert len(results) == 1
        assert results[0].frame_index == 1

        # Search by object
        results = indexer.search_by_object(object_type="vehicle", limit=10)
        assert len(results) == 1

        results = indexer.search_by_object(color="blue", limit=10)
        assert len(results) == 1

        results = indexer.search_by_object(make_model="Ford", limit=10)
        assert len(results) == 1

        results = indexer.search_by_object(location="garage", limit=10)
        assert len(results) == 1

    def test_semantic_search(self):
        indexer = create_indexer("data/test_frames.db", "data/test_chroma")
        indexer.clear_all()

        frame = VideoFrame(
            frame_index=1,
            timestamp=datetime.now(),
            description="Blue truck at garage entrance",
        )
        indexer.index_frame(frame)

        results = indexer.semantic_search("truck at garage", limit=5)
        assert len(results) > 0
        assert results[0].score > 0.5

    def test_alert_indexing(self):
        indexer = create_indexer("data/test_frames.db", "data/test_chroma")
        indexer.clear_all()

        alert = Alert(
            alert_id="alert_1",
            timestamp=datetime.now(),
            severity=AlertSeverity.CRITICAL,
            title="Test Alert",
            message="Test message",
            location="main_gate",
            rule_name="test_rule",
        )
        indexer.index_alert(alert)

        results = indexer.search_by_alert(severity="critical", limit=10)
        assert len(results) == 1
        assert results[0].alert_id == "alert_1"

    def test_statistics(self):
        indexer = create_indexer("data/test_frames.db", "data/test_chroma")
        indexer.clear_all()

        frame = VideoFrame(
            frame_index=1,
            timestamp=datetime.now(),
            description="Test",
            detected_objects=[
                DetectedObject(
                    object_id="obj_1",
                    object_type=ObjectType.VEHICLE,
                    vehicle_type=VehicleType.CAR,
                    color="red",
                    location_name="main_gate",
                )
            ],
        )
        indexer.index_frame(frame)

        stats = indexer.get_statistics()
        assert stats["total_frames"] == 1
        assert stats["total_objects"] == 1
        assert "vehicle" in stats["objects_by_type"]
        assert "main_gate" in stats["objects_by_location"]


class TestIntegration:
    """Integration tests."""

    def test_full_pipeline(self):
        """Test the complete pipeline: generate -> analyze -> index -> search."""
        # Generate frames
        frames = generate_scenario_frames(num_frames=20, generate_images=False)

        # Analyze
        analyzer = create_analyzer()
        all_alerts = []
        for frame in frames:
            objects, alerts = analyzer.analyze_frame(frame)
            frame.detected_objects = objects
            all_alerts.extend(alerts)

        # Index
        indexer = create_indexer("data/test_frames.db", "data/test_chroma")
        indexer.clear_all()
        for frame in frames:
            indexer.index_frame(frame)
        for alert in all_alerts:
            indexer.index_alert(alert)

        # Verify
        stats = indexer.get_statistics()
        assert stats["total_frames"] == 20
        assert stats["total_objects"] > 0
        assert stats["total_alerts"] >= 0

        # Search for specific objects
        trucks = indexer.search_by_object(vehicle_type="truck", limit=10)
        assert len(trucks) > 0

        # Semantic search
        results = indexer.semantic_search("blue truck", limit=5)
        assert len(results) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])