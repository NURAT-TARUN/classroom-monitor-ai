"""
Diagnostic Test Script for Classroom Monitor AI

Run this to check if all components work before running the full app.
Usage: python test_project.py
"""

import sys
import importlib
from typing import Tuple, List
import os

# Color codes for terminal output
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
RESET = "\033[0m"
BOLD = "\033[1m"

print(f"\n{BOLD}{CYAN}🔍 Classroom Monitor AI - Diagnostic Test{RESET}\n")
print("=" * 60)

# Test results
results = []


def test_import(module_name: str, package_name: str = None) -> bool:
    """Test if a module can be imported."""
    if package_name is None:
        package_name = module_name
    
    try:
        importlib.import_module(module_name)
        print(f"{GREEN}✅{RESET} {package_name:<20} - OK")
        return True
    except ImportError as e:
        print(f"{RED}❌{RESET} {package_name:<20} - FAILED: {str(e)[:40]}")
        return False
    except Exception as e:
        print(f"{RED}❌{RESET} {package_name:<20} - ERROR: {str(e)[:40]}")
        return False


def test_camera() -> bool:
    """Test if camera is available."""
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            cap.release()
            print(f"{GREEN}✅{RESET} {'Camera':<20} - Accessible")
            return True
        else:
            print(f"{YELLOW}⚠️ {RESET} {'Camera':<20} - Not found (may not be available on this system)")
            return False
    except Exception as e:
        print(f"{RED}❌{RESET} {'Camera':<20} - ERROR: {str(e)[:40]}")
        return False


def test_database() -> bool:
    """Test database creation and operations."""
    try:
        import sqlite3
        import json
        import numpy as np
        from datetime import datetime
        
        # Create test database
        test_db = "test_attendance.db"
        
        with sqlite3.connect(test_db) as conn:
            cursor = conn.cursor()
            
            # Create tables
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    encoding TEXT NOT NULL
                )
            ''')
            
            # Test insert
            test_encoding = json.dumps(np.random.rand(128).tolist())
            cursor.execute(
                "INSERT INTO users (name, encoding) VALUES (?, ?)",
                ("Test User", test_encoding)
            )
            
            # Test query
            cursor.execute("SELECT * FROM users WHERE name = ?", ("Test User",))
            result = cursor.fetchone()
            
            conn.commit()
        
        # Cleanup
        if os.path.exists(test_db):
            os.remove(test_db)
        
        print(f"{GREEN}✅{RESET} {'Database':<20} - OK")
        return True
    except Exception as e:
        print(f"{RED}❌{RESET} {'Database':<20} - ERROR: {str(e)[:40]}")
        return False


def test_face_detection() -> bool:
    """Test face detection capability."""
    try:
        import numpy as np
        import face_recognition
        from PIL import Image
        
        # Create a dummy image
        dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Try to detect faces (should return empty, but shouldn't error)
        faces = face_recognition.face_locations(dummy_image)
        
        print(f"{GREEN}✅{RESET} {'Face Recognition':<20} - OK")
        return True
    except Exception as e:
        print(f"{RED}❌{RESET} {'Face Recognition':<20} - ERROR: {str(e)[:40]}")
        return False


def test_yolo() -> bool:
    """Test YOLO model availability."""
    try:
        from ultralytics import YOLO
        print(f"{YELLOW}⏳{RESET} {'YOLO Model':<20} - Loading (first time takes time)...")
        
        # This will download the model if not present
        model = YOLO('yolov8n.pt')
        print(f"{GREEN}✅{RESET} {'YOLO Model':<20} - OK (downloaded/cached)")
        return True
    except Exception as e:
        print(f"{RED}❌{RESET} {'YOLO Model':<20} - ERROR: {str(e)[:40]}")
        return False


def test_streamlit() -> bool:
    """Test if Streamlit is installed."""
    try:
        import streamlit as st
        print(f"{GREEN}✅{RESET} {'Streamlit':<20} - OK")
        return True
    except Exception as e:
        print(f"{RED}❌{RESET} {'Streamlit':<20} - ERROR: {str(e)[:40]}")
        return False


# Run all tests
print(f"{CYAN}1. Testing Dependencies:{RESET}\n")

deps_ok = True
deps_ok &= test_import("cv2", "OpenCV")
deps_ok &= test_import("face_recognition", "Face Recognition")
deps_ok &= test_import("numpy", "NumPy")
deps_ok &= test_import("streamlit", "Streamlit")
deps_ok &= test_import("ultralytics", "UltraLytics")
deps_ok &= test_import("PIL", "Pillow")

print(f"\n{CYAN}2. Testing Core Functionality:{RESET}\n")

func_ok = True
func_ok &= test_database()
func_ok &= test_face_detection()
func_ok &= test_yolo()

print(f"\n{CYAN}3. Testing Hardware:{RESET}\n")

hw_ok = True
hw_ok &= test_camera()

print(f"\n{CYAN}4. Testing Framework:{RESET}\n")

fw_ok = test_streamlit()

# Summary
print(f"\n{'=' * 60}")
print(f"{BOLD}Test Summary:{RESET}\n")

status_items = [
    ("Dependencies", deps_ok),
    ("Core Functionality", func_ok),
    ("Hardware", hw_ok),
    ("Framework", fw_ok),
]

for name, status in status_items:
    icon = f"{GREEN}✅{RESET}" if status else f"{RED}❌{RESET}"
    print(f"  {icon} {name}")

print(f"\n{'=' * 60}\n")

# Final recommendation
all_ok = all(status for _, status in status_items)

if all_ok:
    print(f"{GREEN}{BOLD}🎉 All tests passed! Your project is ready to run.{RESET}\n")
    print(f"Run the app with:\n  {CYAN}streamlit run facial_fixed.py{RESET}\n")
    sys.exit(0)
else:
    print(f"{YELLOW}{BOLD}⚠️ Some tests failed. Here's what to do:{RESET}\n")
    
    if not deps_ok:
        print(f"  1. Install dependencies:")
        print(f"     {CYAN}pip install -r requirements.txt{RESET}\n")
    
    if not hw_ok:
        print(f"  2. Connect a webcam/camera to your system.\n")
    
    if not func_ok:
        print(f"  3. Check your Python version (3.8+ required)\n")
    
    print(f"  💡 For YOLO model: First run downloads ~140MB model file")
    print(f"  💡 Make sure you have internet connection for model download\n")
    
    sys.exit(1)
