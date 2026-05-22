"""
Detection Agent for face and phone detection.

Handles face recognition using face_recognition library and
phone detection using YOLO object detection.
"""

import cv2
import face_recognition
import numpy as np
from typing import List, Tuple, Optional
from ultralytics import YOLO
from agents.base_agent import BaseAgent
from agents.config import AgentConfig


class DetectionAgent(BaseAgent):
    """Handles face and phone detection tasks."""

    def _initialize(self) -> None:
        """Load YOLO model for phone detection."""
        try:
            self.yolo_model = YOLO(self.config.YOLO_MODEL)
            self.log_info(f"YOLO model '{self.config.YOLO_MODEL}' loaded successfully.")
        except Exception as e:
            self.log_error(f"Failed to load YOLO model: {e}")
            self.yolo_model = None

    def detect_faces(
        self,
        image: np.ndarray,
        model: str = "hog",
    ) -> Tuple[List[Tuple[int, int, int, int]], List[np.ndarray]]:
        """Detect faces in an image.

        Args:
            image: Input image as numpy array (RGB format)
            model: Detection model ("hog" or "cnn")

        Returns:
            Tuple of (face_locations, face_encodings)
                face_locations: List of (top, right, bottom, left) tuples
                face_encodings: List of 128-dimensional face encodings
        """
        try:
            face_locations = face_recognition.face_locations(image, model=model)
            face_encodings = face_recognition.face_encodings(image, face_locations)
            self.log_info(f"Detected {len(face_locations)} faces in image.")
            return face_locations, face_encodings
        except Exception as e:
            self.log_error(f"Face detection failed: {e}")
            return [], []

    def recognize_faces(
        self,
        face_encodings: List[np.ndarray],
        known_encodings: List[np.ndarray],
        known_names: List[str],
        known_ids: List[int],
    ) -> List[Tuple[str, int, float]]:
        """Recognize faces by comparing with known encodings.

        Args:
            face_encodings: List of face encodings to recognize
            known_encodings: List of known face encodings
            known_names: List of known face names
            known_ids: List of known user IDs

        Returns:
            List of (name, user_id, confidence) tuples
        """
        results = []
        if not known_encodings:
            self.log_warning("No known encodings available.")
            return [("Unknown", -1, 0.0)] * len(face_encodings)

        try:
            for face_encoding in face_encodings:
                matches = face_recognition.compare_faces(
                    known_encodings, face_encoding, tolerance=self.config.FACE_TOLERANCE
                )
                face_distances = face_recognition.face_distance(
                    known_encodings, face_encoding
                )

                best_match_index = np.argmin(face_distances)
                confidence = 1 - face_distances[best_match_index]

                if matches[best_match_index]:
                    name = known_names[best_match_index]
                    user_id = known_ids[best_match_index]
                    results.append((name, user_id, float(confidence)))
                else:
                    results.append(("Unknown", -1, 0.0))
        except Exception as e:
            self.log_error(f"Face recognition failed: {e}")
            return [("Unknown", -1, 0.0)] * len(face_encodings)

        return results

    def detect_phones(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect mobile phones in an image using YOLO.

        Args:
            image: Input image as numpy array (RGB format)

        Returns:
            List of phone bounding boxes as (x1, y1, x2, y2) tuples
        """
        if self.yolo_model is None:
            self.log_error("YOLO model not loaded.")
            return []

        try:
            results = self.yolo_model(
                image,
                classes=[self.config.PHONE_CLASS_ID],
                conf=self.config.YOLO_CONFIDENCE,
                verbose=False,
            )

            phone_boxes = []
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0]
                    phone_boxes.append((int(x1), int(y1), int(x2), int(y2)))

            self.log_info(f"Detected {len(phone_boxes)} phones in image.")
            return phone_boxes
        except Exception as e:
            self.log_error(f"Phone detection failed: {e}")
            return []

    def downsample_image(
        self, image: np.ndarray, factor: Optional[float] = None
    ) -> np.ndarray:
        """Downsample image for faster processing.

        Args:
            image: Input image
            factor: Downsample factor (0-1). Uses config default if None.

        Returns:
            Downsampled image
        """
        factor = factor or self.config.DOWNSAMPLE_FACTOR
        return cv2.resize(image, (0, 0), fx=factor, fy=factor)

    def upsample_boxes(
        self,
        boxes: List[Tuple[int, int, int, int]],
        factor: Optional[float] = None,
    ) -> List[Tuple[int, int, int, int]]:
        """Scale bounding boxes from downsampled image to original resolution.

        Args:
            boxes: List of bounding boxes
            factor: Downsample factor used (0-1). Uses config default if None.

        Returns:
            Scaled bounding boxes
        """
        factor = factor or self.config.DOWNSAMPLE_FACTOR
        scale = 1.0 / factor
        return [(int(x1 * scale), int(y1 * scale), int(x2 * scale), int(y2 * scale)) for x1, y1, x2, y2 in boxes]

    def execute(self, image: np.ndarray, known_encodings: List[np.ndarray] = None):
        """Execute face and phone detection on image.

        Args:
            image: Input image (RGB format)
            known_encodings: Known face encodings for recognition

        Returns:
            Dict with detection results
        """
        # Detect faces
        face_locations, face_encodings = self.detect_faces(image)

        # Detect phones
        phone_boxes = self.detect_phones(image)

        return {
            "face_locations": face_locations,
            "face_encodings": face_encodings,
            "phone_boxes": phone_boxes,
        }

    def cleanup(self) -> None:
        """Cleanup YOLO model."""
        if self.yolo_model:
            del self.yolo_model
        super().cleanup()
