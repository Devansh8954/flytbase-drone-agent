# 🚁 Drone Security Analyst Agent

*A FlytBase Hiring Assignment Prototype*

An autonomous security agent that monitors a property through a docked drone, processing live telemetry and video to detect objects, track them across frames, raise contextual alerts, and provide a searchable index with natural language querying.

---

## 🎯 Features

| Feature | Description |
|---------|-------------|
| **Multi-modal Ingestion** | Synchronized drone telemetry (GPS, altitude, heading, battery) + video frames |
| **Object Detection & Tracking** | Detects persons, vehicles (car/truck/van), drones, packages with attributes (color, make/model) |
| **Zone-aware Context** | Maps detections to property zones (main_gate, garage, loading_dock, etc.) |
| **Persistent Tracking** | Tracks objects across frames with zone dwell time and movement history |
| **Rule-based Alerting** | 6 configurable rules: night loitering, unauthorized vehicles, drone intrusion, speeding, unattended packages |
| **Frame Indexing** | SQLite (structured) + ChromaDB (semantic embeddings) for fast multi-dimensional search |
| **Semantic Search** | Natural language queries: *"blue truck at garage"*, *"person at midnight"* |
| **Video Summary** | AI-generated session summary with follow-up Q&A |
| **Dashboard** | Streamlit UI with live view, alerts, search, timelines, and statistics |

---

## 🏗️ Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Simulator     │────▶│   FrameAnalyzer  │────▶│  FrameIndexer   │
│ (Telemetry +    │     │ (Tracking +      │     │ (SQLite +       │
│  Video Frames)  │     │  Alert Rules)    │     │  ChromaDB)      │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                           │
                        ┌──────────────────┐              │
                        │   Dashboard      │◀─────────────┘
                        │ (Streamlit UI)   │
                        └──────────────────┘
```

### Core Components

| Module | Responsibility |
|--------|----------------|
| `src/models.py` | Data models: Telemetry, VideoFrame, DetectedObject, Alert, TrackedObject |
| `src/simulator.py` | Generates realistic telemetry + video frames with ground-truth scenarios |
| `src/analyzer.py` | Frame analysis: tracking, zone dwell times, alert rule evaluation |
| `src/indexer.py` | Indexing & search: SQLite + ChromaDB with semantic embeddings |
| `src/dashboard.py` | Streamlit web UI for visualization and interaction |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip

### Installation

```bash
# Clone and enter directory
cd d:/Github/flytbase-drone-agent

# Install dependencies with uv
uv sync

# Or with pip
pip install -r requirements.txt
```

### Run CLI Demo

```bash
# Quick demo (50 frames, no images)
uv run python -m src.main demo -n 50

# With synthetic images
uv run python -m src.main demo -n 100 --images
```

### Launch Dashboard

```bash
uv run python -m src.main dashboard
```

Then open http://localhost:8501 in your browser.

### Run Tests

```bash
uv run python -m src.main test
# or
uv run pytest tests/ -v
```

---

## 📊 Dashboard Walkthrough

### 1. Control Panel (Sidebar)
- Generate frames (50-500, with/without synthetic images)
- Enable/disable alert rules
- Playback controls (first/prev/next/last frame slider)
- Session statistics

### 2. Live View Tab
- Current frame with synthetic image or text description
- Detected objects with confidence, attributes, location
- Drone telemetry panel (altitude, heading, speed, battery, GPS)

### 3. Alerts Tab
- Filter by severity (Critical/Warning/Info) and rule
- Alert cards with timestamp, location, related object
- Acknowledge workflow

### 4. Search Tab
- **Semantic Search**: Natural language queries
- **Time Range**: Filter by timestamp
- **Object Properties**: Type, vehicle type, color, make/model, location
- **Statistics**: Charts for objects by type/location, alerts by severity

### 5. Timelines Tab
- Select any tracked object
- Visual timeline of detections over time
- Zone visit histogram
- Detailed frame-by-frame table

### 6. Summary Tab
- AI-generated session summary paragraph
- Key statistics cards
- Object breakdown chart
- Alert timeline scatter plot
- Follow-up Q&A: *"What vehicles were seen?"*, *"When did alerts trigger?"*

---

## 🧪 Test Scenarios

The simulator includes these predefined scenarios:

| Frames | Zone | Object | Behavior |
|--------|------|--------|----------|
| 5-25 | main_gate → garage | Blue Ford F150 (known) | Enter & park |
| 30-45 | garage | White Tesla Model 3 (known) | Park |
| 50-70 | back_entrance | Person (dark clothing) | Loiter (night) |
| 80-100 | loading_dock | Red Chevrolet Silverado | Deliver |
| 120-140 | main_gate | Person | Loiter (midnight) |
| 150-180 | lobby | Brown cardboard package | Stationary |
| 200-210 | perimeter_north | Quadcopter drone | Flyover |

### Expected Alerts
- 🔴 **Critical**: Person at main_gate at midnight (loitering_night rule)
- 🔴 **Critical**: Drone at perimeter (drone_intrusion rule)
- 🟡 **Warning**: Person loitering >5 min at back_entrance
- 🟡 **Warning**: Unknown truck at loading_dock (unauthorized_vehicle)
- 🔵 **Info**: Package unattended >10 min at lobby

---

## 🔍 Example Queries

### Semantic Search
```
"blue truck at garage"
"person at main gate midnight"
"vehicle entering loading dock"
"drone near perimeter"
"package left at lobby"
```

### Structured Search
```python
# All trucks
indexer.search_by_object(vehicle_type="truck")

# Red vehicles at main_gate
indexer.search_by_object(color="red", location="main_gate")

# Frames between 02:00-04:00
indexer.search_by_time(start, end)

# Critical alerts
indexer.search_by_alert(severity="critical")
```

### Follow-up Questions
- "What vehicles were seen?"
- "When did the person appear at the gate?"
- "How many alerts were critical?"
- "Show me the timeline for the blue Ford F150"

---

## 📁 Project Structure

```
flytbase-drone-agent/
├── src/
│   ├── main.py           # CLI entry point (demo, dashboard, test)
│   ├── models.py         # Data models (Pydantic + dataclasses)
│   ├── simulator.py      # Telemetry & video frame simulation
│   ├── analyzer.py       # Frame analysis, tracking, alerting
│   ├── indexer.py        # SQLite + ChromaDB indexing & search
│   └── dashboard.py      # Streamlit web UI
├── tests/
│   └── test_agent.py     # Comprehensive pytest suite
├── docs/
│   └── FEATURE_SPEC.md   # Detailed feature specification
├── data/                 # Generated data (frames.db, chroma/, frames/)
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.10+ |
| Web UI | Streamlit 1.38+ |
| Vector DB | ChromaDB 0.5+ |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Structured DB | SQLite (built-in) |
| Data | Pandas, NumPy |
| Vision (optional) | OpenCV, Pillow, CLIP (transformers) |
| Testing | Pytest |
| Packaging | uv / pyproject.toml |

---

## 📈 Scalability Notes

| Current (Prototype) | Production Target |
|---------------------|-------------------|
| Simulated frames | Real RTSP/WebRTC drone streams |
| Ground-truth detections | YOLOv8/RT-DETR + ByteTrack |
| SQLite | TimescaleDB / PostgreSQL |
| ChromaDB local | Pinecone / Weaviate / Qdrant |
| Single-threaded analyzer | Ray / Kafka distributed workers |
| Rule-based alerts | LLM-assisted reasoning (Claude/GPT-4) |
| CLI/Streamlit | React/Next.js dashboard + API |

---

## 📄 Documentation

- [Feature Specification](docs/FEATURE_SPEC.md) - Detailed requirements, architecture, assumptions
- [Code Documentation](src/) - Inline docstrings and type hints

---

## 🎥 Demo Video

- **Loom Walkthrough**: https://www.loom.com/share/fc6134afb65b4ccc96558670feb56e8b
- **Live Demo**: https://flytbase-drone-agent-kdcogfv7d35vnfrrrsthjs.streamlit.app/

---

## 📝 License

This prototype was built for the FlytBase Agentic AI Engineer hiring assignment.

---

## 🙏 Acknowledgments

Built with assistance from AI tools (Claude Code) for architecture, core logic, dashboard, tests, and documentation.
