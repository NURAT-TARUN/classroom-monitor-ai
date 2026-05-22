"""Fixed version of Classroom Monitor with improved error handling.
Run with: streamlit run facial_fixed.py
"""

import cv2
import face_recognition
import numpy as np
import sqlite3
import streamlit as st
from datetime import datetime, time
import json
from ultralytics import YOLO
import logging
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==========================================
# 1. Database Setup & Helper Functions
# ==========================================
DB_NAME = "attendance.db"


def init_db():
    """Initialize database with error handling."""
    try:
        with sqlite3.connect(DB_NAME) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    encoding TEXT NOT NULL
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    date TEXT,
                    time TEXT,
                    session TEXT,
                    FOREIGN KEY(user_id) REFERENCES users(id),
                    UNIQUE(user_id, date, session) 
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS behavior_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    date TEXT,
                    time TEXT,
                    infraction TEXT,
                    FOREIGN KEY(user_id) REFERENCES users(id),
                    UNIQUE(user_id, date, infraction)
                )
            ''')
            conn.commit()
        logger.info("Database initialized successfully")
        return True
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")
        return False


@st.cache_data(ttl=60)
def load_known_faces():
    """Load known faces with error handling."""
    known_face_encodings = []
    known_face_names = []
    known_face_ids = []
    try:
        with sqlite3.connect(DB_NAME) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id, name, encoding FROM users")
            for row in cursor.fetchall():
                try:
                    known_face_ids.append(row[0])
                    known_face_names.append(row[1])
                    known_face_encodings.append(np.array(json.loads(row[2])))
                except json.JSONDecodeError as e:
                    logger.warning(f"Invalid encoding for user {row[1]}: {e}")
                    continue
    except Exception as e:
        logger.error(f"Failed to load known faces: {e}")
    
    return known_face_ids, known_face_names, known_face_encodings


def get_current_session():
    """Checks the live system time against your desired attendance windows."""
    now = datetime.now().time()
    
    if time(9, 30) <= now <= time(10, 30):
        return "Morning"
    elif time(14, 0) <= now <= time(15, 0):
        return "Afternoon"
        
    return None


def mark_attendance(user_id, session):
    """Mark attendance with error handling."""
    now = datetime.now()
    with sqlite3.connect(DB_NAME) as conn:
        try:
            conn.cursor().execute(
                "INSERT INTO attendance (user_id, date, time, session) VALUES (?, ?, ?, ?)",
                (user_id, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), session)
            )
            conn.commit()
            logger.info(f"Attendance marked for user {user_id}")
            return True
        except sqlite3.IntegrityError:
            logger.debug(f"Duplicate attendance for user {user_id}")
            return False
        except Exception as e:
            logger.error(f"Error marking attendance: {e}")
            return False


def flag_behavior(user_id, infraction):
    """Flag behavior with error handling."""
    now = datetime.now()
    with sqlite3.connect(DB_NAME) as conn:
        try:
            conn.cursor().execute(
                "INSERT INTO behavior_logs (user_id, date, time, infraction) VALUES (?, ?, ?, ?)",
                (user_id, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), infraction)
            )
            conn.commit()
            logger.info(f"Behavior flagged for user {user_id}: {infraction}")
            return True
        except sqlite3.IntegrityError:
            logger.debug(f"Duplicate infraction for user {user_id}")
            return False
        except Exception as e:
            logger.error(f"Error flagging behavior: {e}")
            return False


def check_camera_available():
    """Check if camera is available."""
    try:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            cap.release()
            return True
        cap.release()
        return False
    except Exception as e:
        logger.error(f"Camera check failed: {e}")
        return False


def load_yolo_model():
    """Load YOLO model with error handling."""
    try:
        model = YOLO('yolov8n.pt')
        logger.info("YOLO model loaded successfully")
        return model
    except Exception as e:
        logger.error(f"Failed to load YOLO model: {e}")
        return None


# ==========================================
# 2. Main Streamlit Interface & Logic
# ==========================================
st.set_page_config(page_title="Vision AI Classroom Monitor", layout="wide")

# Initialize database
if not init_db():
    st.error("❌ Failed to initialize database. Please check file permissions.")
    st.stop()

st.title("🎓 Classroom Monitor: Attendance & Mobile Policy")

# Check system requirements
st.sidebar.header("System Status")
with st.sidebar:
    camera_available = check_camera_available()
    camera_status = "✅ Available" if camera_available else "❌ Not Found"
    st.metric("Camera", camera_status)
    
    st.markdown("---")

# Registration section
with st.sidebar:
    st.header("Register New Student")
    new_name = st.text_input("Name")
    img_file_buffer = st.camera_input("Take a photo to register")
    
    if st.button("Register") and img_file_buffer and new_name:
        try:
            bytes_data = img_file_buffer.getvalue()
            cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
            
            if cv2_img is None:
                st.error("❌ Failed to process image")
            else:
                rgb_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
                
                encodings = face_recognition.face_encodings(rgb_img)
                if encodings:
                    encoding_str = json.dumps(encodings[0].tolist())
                    with sqlite3.connect(DB_NAME) as conn:
                        conn.cursor().execute(
                            "INSERT INTO users (name, encoding) VALUES (?, ?)", 
                            (new_name, encoding_str)
                        )
                        conn.commit()
                    st.success(f"✅ {new_name} registered successfully!")
                    st.cache_data.clear()
                    logger.info(f"User registered: {new_name}")
                else:
                    st.error("❌ No face detected. Try again in better lighting.")
        except Exception as e:
            st.error(f"❌ Registration error: {str(e)}")
            logger.error(f"Registration error: {e}")

# Main surveillance section
st.write("### Live High-Resolution Feed")

if not camera_available:
    st.warning("⚠️ No camera detected. Please connect a webcam and refresh.")
else:
    run_camera = st.checkbox("Start/Stop Surveillance")
    FRAME_WINDOW = st.image([])
    status_placeholder = st.empty()
    
    if run_camera:
        try:
            video_capture = cv2.VideoCapture(0)
            
            if not video_capture.isOpened():
                status_placeholder.error("❌ Failed to open camera. Try reconnecting.")
            else:
                # Set camera properties
                video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                video_capture.set(cv2.CAP_PROP_FPS, 30)
                
                status_placeholder.info("📷 Loading models...")
                
                known_ids, known_names, known_encodings = load_known_faces()
                yolo_model = load_yolo_model()
                
                if yolo_model is None:
                    status_placeholder.error("❌ Failed to load YOLO model. Check internet connection.")
                else:
                    status_placeholder.success("✅ Models loaded. Starting surveillance...")
                    
                    process_this_frame = 0
                    FRAMES_TO_SKIP = 6
                    
                    face_locations = []
                    face_names = []
                    mobile_boxes = []
                    
                    max_iterations = 1000
                    iteration_count = 0
                    
                    try:
                        while run_camera and iteration_count < max_iterations:
                            ret, frame = video_capture.read()
                            if not ret:
                                status_placeholder.error("❌ Failed to read from webcam.")
                                break
                            
                            if process_this_frame % FRAMES_TO_SKIP == 0:
                                try:
                                    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                                    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                                    
                                    # --- 1. PHONE DETECTION (YOLO) ---
                                    results = yolo_model(rgb_small_frame, classes=[67], conf=0.4, verbose=False)
                                    mobile_boxes = []
                                    phone_detected = False
                                    
                                    for r in results:
                                        for box in r.boxes:
                                            phone_detected = True
                                            x1, y1, x2, y2 = box.xyxy[0]
                                            mobile_boxes.append((int(x1), int(y1), int(x2), int(y2)))\n                                    \n                                    # --- 2. FACE RECOGNITION ---
                                    face_locations = face_recognition.face_locations(rgb_small_frame)
                                    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
                                    
                                    face_names = []
                                    for face_encoding in face_encodings:
                                        name = "Unknown"
                                        
                                        if len(known_encodings) > 0:
                                            matches = face_recognition.compare_faces(
                                                known_encodings, face_encoding, tolerance=0.6
                                            )
                                            face_distances = face_recognition.face_distance(
                                                known_encodings, face_encoding
                                            )
                                            best_match_index = np.argmin(face_distances)
                                            
                                            if matches[best_match_index]:
                                                name = known_names[best_match_index]
                                                current_user_id = known_ids[best_match_index]
                                                
                                                # A. Validate Attendance Timings
                                                active_session = get_current_session()
                                                if active_session:
                                                    if mark_attendance(current_user_id, active_session):
                                                        status_placeholder.success(
                                                            f"✅ {active_session} attendance logged for {name}!"
                                                        )
                                                
                                                # B. Log Behavioral Infractions
                                                if phone_detected:
                                                    if flag_behavior(current_user_id, "Mobile Phone Use"):
                                                        status_placeholder.warning(
                                                            f"⚠️ {name} flagged for mobile phone usage!"
                                                        )
                                        
                                        face_names.append(name)
                                    
                                except Exception as e:
                                    logger.error(f"Error in detection loop: {e}")
                                    status_placeholder.error(f"❌ Detection error: {str(e)}")
                                    continue
                            
                            process_this_frame += 1
                            
                            # --- 3. DRAWING HIGH-RES ANNOTATIONS ---
                            for (top, right, bottom, left), name in zip(face_locations, face_names):
                                top *= 4
                                right *= 4
                                bottom *= 4
                                left *= 4
                                
                                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
                                cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 0, 0), 1)
                            
                            for (x1, y1, x2, y2) in mobile_boxes:
                                x1 *= 4
                                y1 *= 4
                                x2 *= 4
                                y2 *= 4
                                
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                                cv2.putText(frame, "PHONE", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                            
                            FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                            iteration_count += 1
                    
                    finally:
                        video_capture.release()
                        status_placeholder.info("📴 Surveillance stopped.")
        
        except Exception as e:
            st.error(f"❌ Fatal error: {str(e)}")
            logger.error(f"Fatal error in surveillance: {e}")
