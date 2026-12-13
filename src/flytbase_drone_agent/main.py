"""Main entry point for the Drone Security Analyst Agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from flytbase_drone_agent.simulator import generate_scenario_frames
from flytbase_drone_agent.analyzer import create_analyzer
from flytbase_drone_agent.indexer import create_indexer
from flytbase_drone_agent.models import AlertSeverity


def run_cli_demo(num_frames: int = 50, generate_images: bool = False):
    """Run a CLI demonstration of the agent."""
    print("[DRONE] Drone Security Analyst Agent - CLI Demo")
    print(f"Generating {num_frames} frames...")
    print("=" * 60)

    # Generate frames
    frames = generate_scenario_frames(
        num_frames=num_frames,
        interval_seconds=10,
        generate_images=generate_images,
    )

    # Analyze
    analyzer = create_analyzer()
    all_alerts = []

    print("\n[VIDEO] Processing frames...")
    for frame in frames:
        objects, alerts = analyzer.analyze_frame(frame)
        frame.detected_objects = objects
        all_alerts.extend(alerts)

        # Print frame summary
        if objects:
            obj_descs = [obj.description() for obj in objects]
            print(f"  Frame {frame.frame_index:3d} | {frame.timestamp.strftime('%H:%M:%S')} | {'; '.join(obj_descs)}")

        # Print alerts
        for alert in alerts:
            severity_icon = {"critical": "[CRITICAL]", "warning": "[WARNING]", "info": "[INFO]"}[alert.severity.value]
            print(f"    {severity_icon} ALERT [{alert.severity.value.upper()}] {alert.title}: {alert.message} @ {alert.location}")

    # Index
    print("\n[SEARCH] Indexing frames...")
    indexer = create_indexer()
    indexer.clear_all()
    for frame in frames:
        indexer.index_frame(frame)
    for alert in all_alerts:
        indexer.index_alert(alert)

    # Show statistics
    stats = indexer.get_statistics()
    print("\n[STATS] Index Statistics:")
    print(f"  Total frames: {stats['total_frames']}")
    print(f"  Total objects: {stats['total_objects']}")
    print(f"  Total alerts: {stats['total_alerts']}")
    print(f"  Objects by type: {stats['objects_by_type']}")
    print(f"  Objects by location: {stats['objects_by_location']}")
    print(f"  Alerts by severity: {stats['alerts_by_severity']}")

    # Demo searches
    print("\n[QUERY] Demo Searches:")

    # Search for trucks
    trucks = indexer.search_by_object(vehicle_type="truck", limit=5)
    print(f"  Trucks found: {len(trucks)} frames")
    for f in trucks[:3]:
        print(f"    Frame {f.frame_index}: {f.description[:80]}")

    # Search for people at night
    night_people = indexer.search_by_object(object_type="person", location="main_gate", limit=5)
    print(f"  People at main_gate: {len(night_people)} frames")

    # Semantic search
    results = indexer.semantic_search("blue truck at garage", limit=3)
    print(f"  Semantic 'blue truck at garage': {len(results)} results")
    for r in results:
        print(f"    Score {r.score:.2%}: Frame {r.frame.frame_index} - {r.frame.description[:80]}")

    # Summary
    summary = analyzer.get_summary()
    print("\n[SUMMARY] Session Summary:")
    print(f"  Frames analyzed: {summary['total_frames_analyzed']}")
    print(f"  Objects tracked: {summary['total_objects_tracked']}")
    print(f"  Active objects: {summary['active_objects']}")
    print(f"  Total alerts: {summary['total_alerts']}")

    print("\n[DONE] Demo complete!")
    print(f"[DATA] Data stored in: data/frames.db, data/chroma/")


def run_streamlit():
    """Launch the Streamlit dashboard."""
    import subprocess
    dashboard_path = Path(__file__).parent / "dashboard.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(dashboard_path)])


def main():
    parser = argparse.ArgumentParser(description="Drone Security Analyst Agent")
    parser.add_argument(
        "command",
        choices=["demo", "dashboard", "test"],
        help="Command to run",
    )
    parser.add_argument(
        "-n", "--num-frames",
        type=int,
        default=50,
        help="Number of frames for demo",
    )
    parser.add_argument(
        "--images",
        action="store_true",
        help="Generate synthetic images",
    )

    args = parser.parse_args()

    if args.command == "demo":
        run_cli_demo(args.num_frames, args.images)
    elif args.command == "dashboard":
        run_streamlit()
    elif args.command == "test":
        import pytest
        sys.exit(pytest.main(["tests/", "-v"]))


if __name__ == "__main__":
    main()