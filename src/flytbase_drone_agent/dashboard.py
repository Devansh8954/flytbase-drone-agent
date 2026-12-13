"""Streamlit dashboard for the Drone Security Analyst Agent."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from flytbase_drone_agent.models import Alert, AlertSeverity, VideoFrame, DEFAULT_ALERT_RULES
from flytbase_drone_agent.simulator import generate_scenario_frames, TelemetrySimulator, VideoFrameSimulator
from flytbase_drone_agent.analyzer import FrameAnalyzer, create_analyzer
from flytbase_drone_agent.indexer import FrameIndexer, create_indexer


# Page config
st.set_page_config(
    page_title="Drone Security Analyst Agent",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        color: #64748b;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .alert-critical { border-left: 4px solid #ef4444; }
    .alert-warning { border-left: 4px solid #f59e0b; }
    .alert-info { border-left: 4px solid #3b82f6; }
    .frame-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 0.5rem;
        transition: all 0.2s;
    }
    .frame-card:hover {
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        border-color: #3b82f6;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.5rem 1rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_indexer():
    """Get or create the frame indexer."""
    return create_indexer()


@st.cache_resource
def get_analyzer():
    """Get or create the frame analyzer."""
    return create_analyzer(DEFAULT_ALERT_RULES)


def initialize_session_state():
    """Initialize session state variables."""
    if "frames_generated" not in st.session_state:
        st.session_state.frames_generated = False
    if "current_frame_idx" not in st.session_state:
        st.session_state.current_frame_idx = 0
    if "analysis_running" not in st.session_state:
        st.session_state.analysis_running = False
    if "generated_frames" not in st.session_state:
        st.session_state.generated_frames = []
    if "alerts" not in st.session_state:
        st.session_state.alerts = []
    if "summary" not in st.session_state:
        st.session_state.summary = {}


def generate_and_analyze_frames(num_frames: int = 250, generate_images: bool = True):
    """Generate frames and run analysis."""
    indexer = get_indexer()
    analyzer = get_analyzer()

    # Clear previous data
    indexer.clear_all()
    analyzer.tracked_objects.clear()
    analyzer.zone_dwell_times.clear()
    analyzer.object_counts.clear()
    analyzer.alert_history.clear()
    analyzer.last_alert_time.clear()

    # Generate frames
    with st.spinner(f"Generating {num_frames} frames..."):
        frames = generate_scenario_frames(
            num_frames=num_frames,
            interval_seconds=10,
            generate_images=generate_images,
        )

    # Analyze frames
    all_alerts = []
    progress_bar = st.progress(0)
    status_text = st.empty()

    for i, frame in enumerate(frames):
        detected_objects, alerts = analyzer.analyze_frame(frame)
        frame.detected_objects = detected_objects

        # Index frame
        indexer.index_frame(frame)

        # Index alerts
        for alert in alerts:
            indexer.index_alert(alert)
            all_alerts.append(alert)

        # Update progress
        progress = (i + 1) / num_frames
        progress_bar.progress(progress)
        status_text.text(f"Analyzing frame {i + 1}/{num_frames}...")

    progress_bar.empty()
    status_text.empty()

    # Store in session state
    st.session_state.generated_frames = frames
    st.session_state.alerts = all_alerts
    st.session_state.summary = analyzer.get_summary()
    st.session_state.frames_generated = True
    st.session_state.current_frame_idx = 0

    st.success(f"Generated and analyzed {num_frames} frames!")


def render_header():
    """Render the main header."""
    st.markdown('<h1 class="main-header">🚁 Drone Security Analyst Agent</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Autonomous property monitoring with real-time threat detection</p>', unsafe_allow_html=True)


def render_control_panel():
    """Render the control panel in sidebar."""
    with st.sidebar:
        st.header("🎮 Control Panel")

        # Generation controls
        st.subheader("Frame Generation")
        num_frames = st.slider("Number of frames", 50, 500, 250, 50)
        generate_images = st.checkbox("Generate synthetic images", value=True)

        if st.button("🔄 Generate & Analyze", type="primary", use_container_width=True):
            generate_and_analyze_frames(num_frames, generate_images)
            st.rerun()

        if st.session_state.frames_generated:
            st.success(f"✅ {len(st.session_state.generated_frames)} frames ready")

        st.divider()

        # Playback controls
        if st.session_state.frames_generated:
            st.subheader("Playback")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("⏮️ First", use_container_width=True):
                    st.session_state.current_frame_idx = 0
                    st.rerun()
            with col2:
                if st.button("⏭️ Last", use_container_width=True):
                    st.session_state.current_frame_idx = len(st.session_state.generated_frames) - 1
                    st.rerun()

            col3, col4 = st.columns(2)
            with col3:
                if st.button("◀️ Prev", use_container_width=True):
                    st.session_state.current_frame_idx = max(0, st.session_state.current_frame_idx - 1)
                    st.rerun()
            with col4:
                if st.button("▶️ Next", use_container_width=True):
                    st.session_state.current_frame_idx = min(
                        len(st.session_state.generated_frames) - 1,
                        st.session_state.current_frame_idx + 1
                    )
                    st.rerun()

            # Frame slider
            st.session_state.current_frame_idx = st.slider(
                "Frame",
                0,
                len(st.session_state.generated_frames) - 1,
                st.session_state.current_frame_idx,
            )

        st.divider()

        # Alert rules
        st.subheader("Alert Rules")
        for rule in DEFAULT_ALERT_RULES:
            enabled = st.checkbox(
                rule.name.replace("_", " ").title(),
                value=rule.enabled,
                key=f"rule_{rule.name}"
            )
            # Note: In a real app, we'd update the analyzer's rules here

        st.divider()

        # Stats
        if st.session_state.frames_generated:
            st.subheader("📊 Session Stats")
            summary = st.session_state.summary
            st.metric("Frames Analyzed", summary.get("total_frames_analyzed", 0))
            st.metric("Objects Tracked", summary.get("total_objects_tracked", 0))
            st.metric("Active Objects", summary.get("active_objects", 0))
            st.metric("Total Alerts", summary.get("total_alerts", 0))


def render_current_frame():
    """Render the current frame view."""
    if not st.session_state.frames_generated:
        st.info("👈 Generate frames from the control panel to start monitoring")
        return

    frames = st.session_state.generated_frames
    idx = st.session_state.current_frame_idx
    frame = frames[idx]

    # Frame header
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.subheader(f"Frame {frame.frame_index}")
    with col2:
        st.caption(f"⏰ {frame.timestamp.strftime('%H:%M:%S')}")
    with col3:
        if frame.telemetry:
            st.caption(f"🔋 {frame.telemetry.battery_pct:.0f}% | 📍 {frame.telemetry.altitude_m:.0f}m")

    # Image or description
    if frame.image_path and Path(frame.image_path).exists():
        st.image(frame.image_path, caption=frame.description, use_container_width=True)
    else:
        st.markdown(f"""
        <div class="frame-card">
            <strong>Description:</strong> {frame.description}
        </div>
        """, unsafe_allow_html=True)

    # Detected objects
    if frame.detected_objects:
        st.markdown("### 🎯 Detected Objects")
        for obj in frame.detected_objects:
            confidence_color = "🟢" if obj.confidence > 0.8 else "🟡" if obj.confidence > 0.6 else "🔴"
            with st.expander(f"{confidence_color} {obj.description()} ({obj.confidence:.0%})"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.write(f"**Type:** {obj.object_type.value}")
                    if obj.vehicle_type:
                        st.write(f"**Vehicle:** {obj.vehicle_type.value}")
                    st.write(f"**Color:** {obj.color or 'N/A'}")
                    st.write(f"**Make/Model:** {obj.make_model or 'N/A'}")
                with col_b:
                    st.write(f"**Location:** {obj.location_name or 'Unknown'}")
                    st.write(f"**First Seen:** {obj.first_seen.strftime('%H:%M:%S')}")
                    st.write(f"**Frames:** {len(obj.frame_indices)}")
                    if obj.metadata:
                        st.json(obj.metadata)

    # Telemetry
    if frame.telemetry:
        with st.expander("📡 Telemetry"):
            tel = frame.telemetry
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Altitude", f"{tel.altitude_m:.0f}m")
            col2.metric("Heading", f"{tel.heading_deg:.0f}°")
            col3.metric("Speed", f"{tel.speed_mps:.1f} m/s")
            col4.metric("Battery", f"{tel.battery_pct:.0f}%")
            col1.metric("Lat", f"{tel.latitude:.6f}")
            col2.metric("Lon", f"{tel.longitude:.6f}")
            col3.metric("Gimbal Pitch", f"{tel.gimbal_pitch_deg:.0f}°")
            col4.metric("Gimbal Yaw", f"{tel.gimbal_yaw_deg:.0f}°")


def render_alerts_tab():
    """Render the alerts tab."""
    st.header("🚨 Security Alerts")

    if not st.session_state.alerts:
        st.info("No alerts generated yet. Generate frames to see alerts.")
        return

    # Filter controls
    col1, col2, col3 = st.columns(3)
    with col1:
        severity_filter = st.multiselect(
            "Severity",
            [s.value for s in AlertSeverity],
            default=[s.value for s in AlertSeverity],
        )
    with col2:
        rule_filter = st.multiselect(
            "Rule",
            list(set(a.rule_name for a in st.session_state.alerts)),
            default=list(set(a.rule_name for a in st.session_state.alerts)),
        )
    with col3:
        acknowledged_filter = st.checkbox("Show only unacknowledged", value=False)

    # Filter alerts
    filtered_alerts = st.session_state.alerts
    if severity_filter:
        filtered_alerts = [a for a in filtered_alerts if a.severity.value in severity_filter]
    if rule_filter:
        filtered_alerts = [a for a in filtered_alerts if a.rule_name in rule_filter]
    if acknowledged_filter:
        filtered_alerts = [a for a in filtered_alerts if not a.acknowledged]

    # Alert summary
    alert_counts = {s.value: 0 for s in AlertSeverity}
    for a in filtered_alerts:
        alert_counts[a.severity.value] += 1

    col1, col2, col3 = st.columns(3)
    col1.metric("🔴 Critical", alert_counts["critical"])
    col2.metric("🟡 Warning", alert_counts["warning"])
    col3.metric("🔵 Info", alert_counts["info"])

    # Alert list
    st.markdown("### Alert Log")
    for alert in reversed(filtered_alerts):  # Newest first
        severity_class = f"alert-{alert.severity.value}"
        severity_icon = {"critical": "🔴", "warning": "🟡", "info": "🔵"}[alert.severity.value]

        with st.container():
            st.markdown(f"""
            <div class="frame-card {severity_class}">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <strong>{severity_icon} {alert.title}</strong>
                        <br>
                        <small>{alert.message}</small>
                    </div>
                    <div style="text-align: right;">
                        <small>{alert.timestamp.strftime('%H:%M:%S')}</small>
                        <br>
                        <small>Rule: {alert.rule_name}</small>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("Details"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.write(f"**Location:** {alert.location or 'N/A'}")
                    st.write(f"**Related Objects:** {', '.join(alert.related_objects) or 'None'}")
                with col_b:
                    st.write(f"**Frame:** {alert.metadata.get('frame_index', 'N/A')}")
                    st.write(f"**Object:** {alert.metadata.get('object_description', 'N/A')}")

                if not alert.acknowledged:
                    if st.button("✅ Acknowledge", key=f"ack_{alert.alert_id}"):
                        alert.acknowledged = True
                        # Update in indexer
                        indexer = get_indexer()
                        indexer.index_alert(alert)
                        st.rerun()


def render_index_tab():
    """Render the frame index/search tab."""
    st.header("🔍 Frame Index & Search")

    indexer = get_indexer()

    if not st.session_state.frames_generated:
        st.info("Generate frames first to enable search.")
        return

    # Search tabs
    search_tab, time_tab, object_tab, semantic_tab = st.tabs([
        "🔍 Semantic Search", "⏰ Time Range", "🎯 By Object", "📊 Statistics"
    ])

    with semantic_tab:
        st.subheader("Natural Language Search")
        query = st.text_input(
            "Search frames",
            placeholder="e.g., 'blue truck at garage', 'person at night', 'vehicle entering gate'",
        )
        if query:
            try:
                with st.spinner("Searching..."):
                    results = indexer.semantic_search(query, limit=20)

                if results:
                    st.success(f"Found {len(results)} matching frames")
                    for result in results:
                        frame = result.frame
                        with st.expander(f"Frame {frame.frame_index} - {frame.timestamp.strftime('%H:%M:%S')} (Score: {result.score:.2%})"):
                            st.write(frame.description)
                            if frame.image_path and Path(frame.image_path).exists():
                                st.image(frame.image_path, width=400)
                else:
                    st.warning("No matches found")
            except Exception as e:
                st.warning("Semantic search not available. Generate frames first.")

    with time_tab:
        st.subheader("Search by Time Range")
        col1, col2 = st.columns(2)
        with col1:
            start_time = st.time_input("Start time", value=datetime.now().replace(hour=0, minute=0).time())
        with col2:
            end_time = st.time_input("End time", value=datetime.now().replace(hour=23, minute=59).time())

        if st.button("Search"):
            start_dt = datetime.combine(datetime.now().date(), start_time)
            end_dt = datetime.combine(datetime.now().date(), end_time)
            frames = indexer.search_by_time(start_dt, end_dt, limit=100)
            st.write(f"Found {len(frames)} frames")
            for frame in frames[:20]:
                with st.expander(f"Frame {frame.frame_index} - {frame.timestamp.strftime('%H:%M:%S')}"):
                    st.write(frame.description)

    with object_tab:
        st.subheader("Search by Object Properties")
        col1, col2 = st.columns(2)
        with col1:
            obj_type = st.selectbox("Object Type", ["", "person", "vehicle", "drone", "package"])
            vehicle_type = st.selectbox("Vehicle Type", ["", "car", "truck", "van", "motorcycle", "bicycle"])
        with col2:
            color = st.text_input("Color (optional)")
            location = st.selectbox("Location", ["", "main_gate", "garage", "back_entrance", "loading_dock", "perimeter_north", "perimeter_south", "lobby"])

        if st.button("Search Objects"):
            try:
                frames = indexer.search_by_object(
                    object_type=obj_type or None,
                    vehicle_type=vehicle_type or None,
                    color=color or None,
                    location=location or None,
                    limit=50,
                )
                st.write(f"Found {len(frames)} frames")
                for frame in frames[:20]:
                    with st.expander(f"Frame {frame.frame_index} - {frame.timestamp.strftime('%H:%M:%S')}"):
                        st.write(frame.description)
            except Exception:
                st.warning("Search not available. Generate frames first.")

    with semantic_tab:
        try:
            stats = indexer.get_statistics()
            st.subheader("Index Statistics")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Frames", stats["total_frames"])
            col2.metric("Total Objects", stats["total_objects"])
            col3.metric("Total Alerts", stats["total_alerts"])
            col4.metric("Time Range", f"{stats['time_range']['start'][:16]} to {stats['time_range']['end'][:16]}")

            # Charts
            if stats["objects_by_type"]:
                fig = px.pie(
                    values=list(stats["objects_by_type"].values()),
                    names=list(stats["objects_by_type"].keys()),
                    title="Objects by Type"
                )
                st.plotly_chart(fig, use_container_width=True)

            if stats["objects_by_location"]:
                fig = px.bar(
                    x=list(stats["objects_by_location"].keys()),
                    y=list(stats["objects_by_location"].values()),
                    title="Objects by Location",
                    labels={"x": "Location", "y": "Count"}
                )
                st.plotly_chart(fig, use_container_width=True)

            if stats["alerts_by_severity"]:
                fig = px.bar(
                    x=list(stats["alerts_by_severity"].keys()),
                    y=list(stats["alerts_by_severity"].values()),
                    title="Alerts by Severity",
                    color=list(stats["alerts_by_severity"].keys()),
                    color_discrete_map={"critical": "#ef4444", "warning": "#f59e0b", "info": "#3b82f6"},
                )
                st.plotly_chart(fig, use_container_width=True)
        except Exception:
            st.info("Statistics not available. Generate frames first.")


def render_timeline_tab():
    """Render the object timeline tab."""
    st.header("📈 Object Timelines")

    indexer = get_indexer()

    if not st.session_state.frames_generated:
        st.info("Generate frames first to view timelines.")
        return

    try:
        # Get all tracked objects
        with indexer._get_db() as conn:
            obj_rows = conn.execute(
                "SELECT DISTINCT object_id, object_type, vehicle_type, color, make_model, location_name "
                "FROM frame_objects ORDER BY object_id"
            ).fetchall()

        if not obj_rows:
            st.info("No objects tracked yet.")
            return
    except Exception as e:
        st.warning("Timeline data not available. Generate frames first.")
        return

    # Object selector
    obj_options = {
        f"{row['object_id']} ({row['object_type']}{' - ' + row['vehicle_type'] if row['vehicle_type'] else ''}{' - ' + row['color'] if row['color'] else ''}{' - ' + row['make_model'] if row['make_model'] else ''})": row['object_id']
        for row in obj_rows
    }

    selected_obj = st.selectbox("Select Object", list(obj_options.keys()))
    if selected_obj:
        object_id = obj_options[selected_obj]
        timeline = indexer.get_object_timeline(object_id)

        if timeline:
            st.subheader(f"Timeline for {selected_obj}")

            # Timeline visualization
            df = pd.DataFrame(timeline)
            df['timestamp'] = pd.to_datetime(df['timestamp'])

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df['timestamp'],
                y=df['frame_index'],
                mode='lines+markers',
                name='Detections',
                line=dict(color='#3b82f6', width=2),
                marker=dict(size=8),
                hovertemplate='Frame: %{y}<br>Time: %{x|%H:%M:%S}<br>Location: %{customdata}<extra></extra>',
                customdata=df['location_name']
            ))
            fig.update_layout(
                title="Object Detections Over Time",
                xaxis_title="Time",
                yaxis_title="Frame Index",
                height=400,
                template="plotly_white"
            )
            st.plotly_chart(fig, use_container_width=True)

            # Zone visits
            zone_counts = df['location_name'].value_counts()
            if len(zone_counts) > 0:
                fig2 = px.bar(
                    x=zone_counts.index,
                    y=zone_counts.values,
                    title="Zone Visits",
                    labels={"x": "Zone", "y": "Detections"}
                )
                st.plotly_chart(fig2, use_container_width=True)

            # Detailed table
            st.dataframe(df[['frame_index', 'timestamp', 'location_name', 'object_type', 'vehicle_type', 'color', 'make_model']], use_container_width=True)


def render_summary_tab():
    """Render the video summary tab."""
    st.header("📝 Video Summary")

    if not st.session_state.frames_generated:
        st.info("Generate frames first to see summary.")
        return

    analyzer = get_analyzer()
    summary = st.session_state.summary

    # AI-generated summary (simulated)
    st.subheader("AI-Generated Summary")

    # Build context for summary
    total_frames = len(st.session_state.generated_frames)
    total_alerts = len(st.session_state.alerts)
    critical_alerts = sum(1 for a in st.session_state.alerts if a.severity == AlertSeverity.CRITICAL)
    unique_objects = summary.get("total_objects_tracked", 0)
    object_counts = summary.get("object_counts", {})

    # Generate summary text
    object_summary = ", ".join(f"{count} {obj_type}" for obj_type, count in object_counts.items())

    summary_text = (
        f"Over {total_frames} frames spanning {(total_frames * 10) // 60} minutes, "
        f"the drone detected {unique_objects} unique objects ({object_summary}). "
        f"The system raised {total_alerts} security alerts ({critical_alerts} critical). "
    )

    # Add notable events
    notable_events = []
    for alert in st.session_state.alerts:
        if alert.severity == AlertSeverity.CRITICAL:
            notable_events.append(f"{alert.title} at {alert.timestamp.strftime('%H:%M')}")

    if notable_events:
        summary_text += " Notable events: " + "; ".join(notable_events[:3]) + "."

    st.markdown(f"""
    <div class="frame-card" style="font-size: 1.1rem; line-height: 1.6;">
        {summary_text}
    </div>
    """, unsafe_allow_html=True)

    # Key statistics
    st.subheader("Key Statistics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Duration", f"{(total_frames * 10) // 60} min")
    col2.metric("Frames", total_frames)
    col3.metric("Unique Objects", unique_objects)
    col4.metric("Alerts", total_alerts)

    # Object breakdown
    if object_counts:
        st.subheader("Object Breakdown")
        df = pd.DataFrame(list(object_counts.items()), columns=["Type", "Count"])
        fig = px.bar(df, x="Type", y="Count", title="Detected Objects by Type")
        st.plotly_chart(fig, use_container_width=True)

    # Alert timeline
    if st.session_state.alerts:
        st.subheader("Alert Timeline")
        alert_df = pd.DataFrame([
            {
                "Time": a.timestamp,
                "Severity": a.severity.value,
                "Rule": a.rule_name,
                "Location": a.location or "N/A",
            }
            for a in st.session_state.alerts
        ])
        fig = px.scatter(
            alert_df, x="Time", y="Rule", color="Severity",
            color_discrete_map={"critical": "#ef4444", "warning": "#f59e0b", "info": "#3b82f6"},
            hover_data=["Location"],
            title="Alerts Over Time"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    # Follow-up Q&A
    st.subheader("❓ Ask a Follow-up Question")
    question = st.text_input(
        "Ask about the video",
        placeholder="e.g., 'What vehicles were seen?', 'When did the person appear at the gate?'",
    )

    if question:
        # Simple rule-based Q&A (in production, use LLM with indexed context)
        answer = answer_question(question, indexer=get_indexer(), frames=st.session_state.generated_frames)
        st.markdown(f"**Answer:** {answer}")


def answer_question(question: str, indexer: FrameIndexer, frames: list[VideoFrame]) -> str:
    """Answer a follow-up question about the video."""
    q = question.lower()

    # Vehicle questions
    if "vehicle" in q or "truck" in q or "car" in q:
        vehicle_frames = indexer.search_by_object(object_type="vehicle", limit=100)
        if vehicle_frames:
            vehicles = set()
            for f in vehicle_frames:
                for obj in f.detected_objects:
                    if obj.object_type.value == "vehicle":
                        desc = obj.description()
                        vehicles.add(desc)
            return f"Vehicles detected: {', '.join(list(vehicles)[:10])}" + ("..." if len(vehicles) > 10 else "")

    # Person questions
    if "person" in q or "people" in q:
        person_frames = indexer.search_by_object(object_type="person", limit=100)
        if person_frames:
            locations = set()
            times = []
            for f in person_frames:
                for obj in f.detected_objects:
                    if obj.object_type.value == "person":
                        locations.add(obj.location_name or "unknown")
                        times.append(f.timestamp.strftime("%H:%M"))
            return f"People detected at: {', '.join(locations)}. Times: {', '.join(times[:10])}"

    # Time questions
    if "when" in q or "time" in q:
        if "gate" in q:
            gate_frames = indexer.search_by_object(location="main_gate", limit=50)
            times = [f.timestamp.strftime("%H:%M") for f in gate_frames[:10]]
            return f"Activity at main gate: {', '.join(times)}"

    # Alert questions
    if "alert" in q:
        critical = [a for a in st.session_state.alerts if a.severity == AlertSeverity.CRITICAL]
        return f"Total alerts: {len(st.session_state.alerts)}. Critical: {len(critical)}. Latest: {st.session_state.alerts[-1].title if st.session_state.alerts else 'None'}"

    # Count questions
    if "how many" in q:
        return f"Total frames: {len(frames)}, Unique objects: {len(set(obj.object_id for f in frames for obj in f.detected_objects))}, Alerts: {len(st.session_state.alerts)}"

    return "I can answer questions about vehicles, people, alerts, times, and counts. Try asking: 'What vehicles were seen?', 'When did alerts trigger?', 'How many people were detected?'"


def main():
    """Main dashboard entry point."""
    initialize_session_state()
    render_header()
    render_control_panel()

    # Main content tabs
    if st.session_state.frames_generated:
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📹 Live View", "🚨 Alerts", "🔍 Search", "📈 Timelines", "📝 Summary"
        ])

        with tab1:
            render_current_frame()

        with tab2:
            render_alerts_tab()

        with tab3:
            render_index_tab()

        with tab4:
            render_timeline_tab()

        with tab5:
            render_summary_tab()
    else:
        # Welcome screen
        st.markdown("""
        ## Welcome to the Drone Security Analyst Agent

        This prototype demonstrates an autonomous security agent that monitors a property
        using a docked drone with live video and telemetry.

        ### Features
        - **Real-time object detection**: Identifies vehicles, people, drones, and packages
        - **Smart alerting**: Rule-based alerts for loitering, unauthorized access, speeding, etc.
        - **Frame indexing**: Search frames by time, object properties, or natural language
        - **Object tracking**: Follow objects across frames with zone visit history
        - **Video summarization**: AI-generated summary with follow-up Q&A

        ### Getting Started
        1. Adjust frame count in the sidebar
        2. Click **Generate & Analyze** to create a simulation
        3. Explore the tabs to see detection results, alerts, and search

        ### Scenario
        The simulation includes:
        - 🚛 Blue Ford F150 entering at main gate, parking at garage
        - 🚗 White Tesla Model 3 at garage
        - 🚚 Red Chevrolet Silverado at loading dock
        - 👤 Person loitering at back entrance (night)
        - 👤 Person at main gate (midnight)
        - 📦 Package left at lobby
        - 🛸 Drone flyover at perimeter
        """)


if __name__ == "__main__":
    main()