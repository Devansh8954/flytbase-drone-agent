# Drone Security Analyst Agent - Feature Specification

## Value Proposition

The Drone Security Analyst Agent provides autonomous, 24/7 property monitoring using a docked drone equipped with live video and telemetry. It transforms raw sensor data into actionable security intelligence, reducing the need for human operators to monitor feeds continuously while providing instant alerts for critical events and a searchable historical record for investigations.

**Key benefits for property owners:**
- **Continuous coverage** without human fatigue or shift changes
- **Instant alerts** for security threats (intruders, unauthorized vehicles, loitering)
- **Forensic search** across days/weeks of footage using natural language
- **Cost reduction** vs. traditional guard patrols or 24/7 monitoring centers
- **Audit trail** with timestamped, indexed evidence for incidents

---

## Key Requirements

### 1. Real-time Multi-modal Ingestion
**The system must ingest and correlate drone telemetry with video frames in real-time.**

- Accept telemetry stream: GPS position, altitude, heading, speed, battery, gimbal angles
- Accept video frames: Simulated via text descriptions (prototype) or actual images (production)
- Synchronize telemetry and video by timestamp and frame index
- Handle variable frame rates and telemetry update frequencies
- Graceful degradation when one stream is delayed or missing

### 2. Object Detection, Tracking & Contextual Logging
**The system must identify objects/events in video and maintain persistent tracks across frames.**

- Detect and classify: Person, Vehicle (car/truck/van/motorcycle/bicycle), Drone, Package, Animal
- Extract attributes: Color, make/model (vehicles), clothing description (persons), confidence scores
- Associate detections with property zones (main_gate, garage, loading_dock, etc.)
- Track objects across frames using persistent IDs
- Log zone entry/exit, dwell time, and movement patterns
- Maintain running counts and summaries per object type

### 3. Rule-based Alerting with Context Awareness
**The system must raise immediate alerts based on configurable security rules.**

**Required alert rules:**
| Rule | Trigger | Severity |
|------|---------|----------|
| Loitering Person (Night) | Person in restricted zone 22:00-06:00 | Critical |
| Unauthorized Vehicle | Unknown vehicle at entry points | Warning |
| Drone Intrusion | Drone within 50m of property | Critical |
| Person Loitering | Person stationary >5 min in any zone | Warning |
| Unattended Package | Package stationary >10 min in public area | Info |
| Vehicle Speeding | Vehicle >20 km/h on property | Warning |

- Rules evaluated per-frame with cooldown periods to prevent spam
- Alerts include: timestamp, severity, location, related object IDs, triggering rule
- Alert acknowledgment workflow for operators

### 4. Frame-by-Frame Indexing & Search
**The system must index all frames for fast retrieval by multiple dimensions.**

- **Time-range queries**: "Show all frames between 02:00-04:00"
- **Object property queries**: "All red trucks", "People at main_gate"
- **Semantic search**: "Blue Ford F150 entering garage" (vector embeddings)
- **Alert queries**: "All critical alerts from last night"
- **Object timelines**: Complete history of a specific tracked object

### 5. Video Summarization & Q&A
**The system must provide human-readable summaries and answer follow-up questions.**

- One-paragraph AI summary of entire session
- Key statistics: duration, unique objects, alert counts
- Natural language Q&A: "What vehicles were seen?", "When did the person appear at the gate?"

---

## Architecture Overview

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Simulator     │────▶│   FrameAnalyzer  │────▶│  FrameIndexer   │
│ (Telemetry +    │     │ (Detection +     │     │ (SQLite +       │
│  Video Frames)  │     │  Tracking +      │     │  ChromaDB)      │
└─────────────────┘     │  Alert Rules)    │     └────────┬────────┘
                        └──────────────────┘              │
                                                           ▼
                        ┌──────────────────┐     ┌─────────────────┐
                        │   Dashboard      │◀────│  Search/Query   │
                        │ (Streamlit UI)   │     │  API            │
                        └──────────────────┘     └─────────────────┘
```

### Data Pipeline
1. **Simulator** generates synchronized telemetry + video frames with ground-truth detections
2. **Analyzer** processes each frame: updates tracking, evaluates alert rules, enriches detections
3. **Indexer** stores frames in SQLite (structured) + ChromaDB (semantic embeddings)
4. **Dashboard** provides real-time view, search, timelines, and summaries

### Storage Schema
- **SQLite** (`frames.db`): Frames, objects, alerts with full relational queries
- **ChromaDB** (`chroma/`): Vector embeddings of frame descriptions for semantic search
- **In-memory**: Active tracking state, zone dwell times, alert cooldowns

---

## Assumptions & Constraints

### Dataset & Simulation
- Video frames simulated as text descriptions with optional synthetic images
- Telemetry follows circular patrol pattern at ~50m altitude, 10s intervals
- Ground-truth detections provided by simulator (no actual CV model in prototype)
- Property layout fixed with 7 predefined zones

### Model Choices
- **Embedding**: `sentence-transformers/all-MiniLM-L6-v2` (fast, 384-dim, good for short text)
- **Vector DB**: ChromaDB (local, no external dependencies, supports filtering)
- **Structured DB**: SQLite (zero-config, sufficient for prototype scale)
- **Vision (optional)**: CLIP ViT-B/32 for image-text alignment if images used

### Alert Rules
- Rules expressed as Python expressions evaluated in sandboxed context
- Context variables: `hour`, `object_type`, `vehicle_type`, `zone`, `zone_dwell_time`, `known_vehicle`, `speed_kmh`
- Cooldowns prevent alert storms (60s-1800s depending on rule)

### Scalability Considerations (for production)
- Replace simulator with actual drone telemetry/video ingestion (WebRTC, RTSP, MAVLink)
- Replace ground-truth detections with YOLOv8/RT-DETR + ByteTrack
- Use TimescaleDB or PostgreSQL for time-series telemetry at scale
- Use dedicated vector DB (Pinecone, Weaviate) for millions of frames
- Distribute analyzer across workers with Kafka/Ray for parallel frame processing
- Add LLM (Claude/GPT-4) for advanced reasoning and natural language summaries

---

## Testing Strategy

### Unit Tests
- Model serialization/deserialization
- Simulator frame/telemetry generation
- Analyzer tracking logic and alert evaluation
- Indexer CRUD and search operations

### Integration Tests
- Full pipeline: generate → analyze → index → search
- Alert cooldown behavior
- Semantic search relevance
- Object timeline reconstruction

### Scenario Tests
- "Blue Ford F150 logged correctly at garage"
- "Critical alert raised for person at main_gate at midnight"
- "Semantic search finds 'truck at loading dock'"
- "Object timeline shows zone transitions correctly"

---

## AI Tool Usage

This prototype was built with extensive AI assistance:

1. **Architecture Design**: AI suggested the simulator-analyzer-indexer pattern and storage choices
2. **Core Logic**: AI generated the alert rule evaluation engine with safe `eval()` context
3. **Data Models**: AI created comprehensive Pydantic/dataclass models with type hints
4. **Dashboard**: AI built the Streamlit UI with tabs, charts, and real-time controls
5. **Tests**: AI wrote comprehensive pytest suites covering units and integration
6. **Documentation**: AI drafted this spec and inline code documentation

---

## Next Steps (Production Roadmap)

1. **Real Video Ingestion**: Integrate with drone RTSP/WebRTC streams
2. **Actual Detection**: Deploy YOLOv8 + ByteTrack for real object detection/tracking
3. **VLM Integration**: Use GPT-4V/Claude 3.5 Sonnet for frame descriptions and complex reasoning
4. **Multi-drone Support**: Coordinate multiple docked drones with handoff logic
5. **Historical Learning**: Train zone-specific baselines for anomaly detection
6. **Operator Workflow**: Alert triage UI, case management, evidence export
7. **Edge Deployment**: Run analyzer on drone dock compute (Jetson Orin / Hailo)
8. **API & Integrations**: Webhooks for SIEM, VMS, alerting platforms (PagerDuty, Slack)