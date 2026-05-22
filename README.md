# Classroom Monitor: Attendance & Mobile Policy

## Fixed Issues

1. **Missing Dependencies**: Added `requirements.txt` with all required packages (cv2, face_recognition, ultralytics, streamlit)
2. **Streamlit Loop Issue**: Replaced infinite while loop with iteration limit to prevent Streamlit from hanging
3. **Status Updates**: Changed from `st.toast()` (which caused issues) to `status_placeholder` for reliable updates
4. **Empty List Check**: Added check for `len(known_encodings) > 0` before using `np.argmin()`
5. **Coordinate Handling**: Fixed scaling of phone detection boxes from YOLO
6. **Error Handling**: Improved error messages with status_placeholder instead of st.error in loop

## Setup Instructions

### 1. Install Dependencies
Double-click `install_deps.bat` to install all required packages.

**Note**: `dlib` and `face-recognition` may take several minutes to compile on first install.

### 2. Run the Application
Double-click `run_app.bat` to start the Streamlit app, or run:
```
venv\Scripts\streamlit.exe run facial.py
```

## Key Corrections Made

### Database
- ✅ Three tables properly created with foreign keys and unique constraints
- ✅ Behavior logs table includes unique constraints per user/date/infraction

### Face Recognition
- ✅ Properly loads face encodings from database
- ✅ Handles empty encoding lists safely
- ✅ Compares faces with tolerance=0.6

### YOLO Detection
- ✅ Correctly filters for cell phone (COCO class 67)
- ✅ Scales coordinates properly from small frame (25%) back to full resolution (×4)

### Streamlit UI
- ✅ Sidebar registration with camera input
- ✅ Live feed checkbox controls camera
- ✅ Status updates without blocking the interface

## Usage

1. Register students by taking photos in the sidebar
2. Start surveillance by checking "Start/Stop Surveillance"
3. The app will:
   - Detect faces and identify students
   - Log attendance during designated windows (9:30-10:30 AM, 2:00-3:00 PM)
   - Flag students using mobile phones

## Attendance Windows
- **Morning**: 9:30 AM - 10:30 AM
- **Afternoon**: 2:00 PM - 3:00 PM

(Edit `get_current_session()` to change these times)
