# Classroom Monitor AI - Agents Module

This module provides a modular, agent-based architecture for the Classroom Monitor system. Each agent is responsible for a specific domain of functionality.

## Architecture Overview

The agents module follows a **modular agent pattern** where each agent encapsulates specific responsibilities:

```
┌─────────────────────────────────────────────────────────┐
│         Streamlit Frontend (facial.py)                  │
└──────────────────┬──────────────────────────────────────┘
                   │
        ┌──────────┴──────────┐
        │                     │
   ┌────▼─────────┐    ┌─────▼──────────┐
   │ Detection    │    │ Attendance     │
   │ Agent        │    │ Agent          │
   │ - Face Rec   │    │ - Session Track│
   │ - Phone Det  │    │ - Time Windows │
   └────┬─────────┘    └─────┬──────────┘
        │                     │
        │   ┌─────────────────┘
        │   │
        └───┼──────────────┐
            │              │
        ┌───▼────────┐  ┌──▼─────────────┐
        │ Database   │  │ Config         │
        │ Agent      │  │ - Settings     │
        │ - Users    │  │ - Thresholds   │
        │ - Logging  │  │ - Windows      │
        └────────────┘  └────────────────┘
```

## Agents

### 1. DatabaseAgent
Manages all database operations using SQLite.

**Responsibilities:**
- User registration with face encodings
- Attendance logging
- Behavior violation tracking
- Report generation

**Methods:**
```python
register_user(name, face_encoding) -> bool
get_all_users() -> (user_ids, names, encodings)
mark_attendance(user_id, session) -> bool
flag_behavior(user_id, infraction) -> bool
get_attendance_report(date) -> List[dict]
```

**Usage:**
```python
from agents import DatabaseAgent, AgentConfig

config = AgentConfig()
db_agent = DatabaseAgent(config)

# Register a user
db_agent.register_user("John Doe", face_encoding)

# Mark attendance
db_agent.mark_attendance(user_id=1, session="Morning")

# Log behavior
db_agent.flag_behavior(user_id=1, infraction="Mobile Phone Use")
```

### 2. DetectionAgent
Handles face recognition and phone detection using YOLO.

**Responsibilities:**
- Face detection and encoding
- Face recognition (matching against known faces)
- Mobile phone detection
- Image processing utilities

**Methods:**
```python
detect_faces(image, model="hog") -> (face_locations, face_encodings)
recognize_faces(face_encodings, known_encodings, known_names, known_ids) -> List[Tuple]
detect_phones(image) -> List[phone_boxes]
downsample_image(image, factor) -> downsampled_image
upsample_boxes(boxes, factor) -> scaled_boxes
```

**Usage:**
```python
from agents import DetectionAgent
import cv2

detection = DetectionAgent()

# Detect and recognize faces
face_locations, face_encodings = detection.detect_faces(rgb_image)
recognized = detection.recognize_faces(face_encodings, known_encodings, known_names, known_ids)

# Detect phones
phone_boxes = detection.detect_phones(rgb_image)
```

### 3. AttendanceAgent
Manages attendance sessions and time window tracking.

**Responsibilities:**
- Determine current attendance session
- Track time windows
- Session validation

**Methods:**
```python
get_current_session() -> Optional[str]
is_in_session_window() -> bool
get_time_to_next_session() -> Tuple[str, str]
should_mark_attendance(user_id, db_agent) -> bool
```

**Usage:**
```python
from agents import AttendanceAgent

attendance = AttendanceAgent()

# Check current session
session = attendance.get_current_session()  # "Morning" or "Afternoon" or None

if attendance.is_in_session_window():
    print("Attendance window is active")
```

### 4. BaseAgent
Abstract base class for all agents.

**Features:**
- Logging support
- Configuration management
- Context manager support
- Standard lifecycle methods

## Configuration

### AgentConfig
Centralized configuration for all agents.

```python
from agents import AgentConfig

config = AgentConfig(
    DB_NAME="attendance.db",
    FACE_TOLERANCE=0.6,
    FRAME_WIDTH=1920,
    FRAME_HEIGHT=1080,
    YOLO_MODEL="yolov8n.pt",
    PHONE_CLASS_ID=67,
    YOLO_CONFIDENCE=0.4,
    MORNING_START=(9, 30),
    MORNING_END=(10, 30),
    AFTERNOON_START=(14, 0),
    AFTERNOON_END=(15, 0),
)
```

## Integration with Streamlit

The modular agents can be used in `facial.py` for cleaner separation of concerns:

```python
import streamlit as st
from agents import DatabaseAgent, DetectionAgent, AttendanceAgent, AgentConfig

# Initialize agents
config = AgentConfig()
db_agent = DatabaseAgent(config)
detection_agent = DetectionAgent(config)
attendance_agent = AttendanceAgent(config)

# In sidebar - registration
if st.button("Register") and img_buffer and name:
    face_encoding = detection_agent.detect_faces(rgb_image)[1][0]
    db_agent.register_user(name, face_encoding)

# In main loop - surveillance
if run_camera:
    face_locs, face_encs = detection_agent.detect_faces(frame)
    phone_boxes = detection_agent.detect_phones(frame)
    
    recognized = detection_agent.recognize_faces(
        face_encs, known_encs, known_names, known_ids
    )
    
    for name, user_id, confidence in recognized:
        session = attendance_agent.get_current_session()
        if session:
            db_agent.mark_attendance(user_id, session)
        
        if phone_boxes:
            db_agent.flag_behavior(user_id, "Mobile Phone Use")
```

## Advanced Usage

### Context Manager Pattern

```python
from agents import DetectionAgent, DatabaseAgent

# Resources automatically cleaned up on exit
with DetectionAgent() as detection, DatabaseAgent() as db:
    face_locs, face_encs = detection.detect_faces(image)
    db.register_user("Jane", face_encs[0])
```

### Custom Configuration

```python
from agents import AgentConfig, DetectionAgent

# Override specific settings
config = AgentConfig(
    YOLO_CONFIDENCE=0.5,  # More strict phone detection
    FACE_TOLERANCE=0.5,    # Stricter face matching
    FRAME_WIDTH=2560,      # Higher resolution
)

detection = DetectionAgent(config)
```

## Testing

Example unit tests:

```python
from agents import AttendanceAgent, AgentConfig
from datetime import time

def test_session_detection():
    agent = AttendanceAgent()
    
    # Would need to mock datetime for testing
    session = agent.get_current_session()
    assert session in [None, "Morning", "Afternoon"]

def test_config_windows():
    config = AgentConfig()
    morning_start, morning_end = config.get_morning_window()
    
    assert morning_start == time(9, 30)
    assert morning_end == time(10, 30)
```

## Performance Considerations

1. **Face Detection**: Downsampled frames (25% resolution) process faster. Use hog model for CPU, cnn for GPU.
2. **YOLO Model**: YOLOv8n is lightweight. Use larger models for higher accuracy.
3. **Database**: SQLite with UNIQUE constraints prevents duplicate logging.
4. **Caching**: Face encodings should be cached and reloaded periodically.

## Future Enhancements

- [ ] Multi-camera support
- [ ] Cloud database backend
- [ ] REST API agents
- [ ] Parallel processing agent
- [ ] Alert/notification agent
- [ ] Report generation agent
- [ ] Analytics agent
