"""
Database Agent for managing SQLite operations.

Handles user registration, attendance logging, and behavior tracking.
"""

import sqlite3
import json
from typing import List, Tuple, Optional
import numpy as np
from datetime import datetime
from agents.base_agent import BaseAgent
from agents.config import AgentConfig


class DatabaseAgent(BaseAgent):
    """Manages all database operations for classroom monitoring."""

    def _initialize(self) -> None:
        """Initialize and create database tables if needed."""
        self.init_db()
        self.log_info("Database initialized successfully.")

    def init_db(self) -> None:
        """Create database tables if they don't exist."""
        with sqlite3.connect(self.config.DB_NAME) as conn:
            cursor = conn.cursor()

            # Users table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    encoding TEXT NOT NULL
                )
            """)

            # Attendance table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    date TEXT,
                    time TEXT,
                    session TEXT,
                    FOREIGN KEY(user_id) REFERENCES users(id),
                    UNIQUE(user_id, date, session)
                )
            """)

            # Behavior logs table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS behavior_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    date TEXT,
                    time TEXT,
                    infraction TEXT,
                    FOREIGN KEY(user_id) REFERENCES users(id),
                    UNIQUE(user_id, date, infraction)
                )
            """)

            conn.commit()

    def register_user(self, name: str, face_encoding: np.ndarray) -> bool:
        """Register a new user with face encoding.

        Args:
            name: User's name
            face_encoding: Face encoding as numpy array

        Returns:
            True if registration successful, False otherwise
        """
        try:
            encoding_str = json.dumps(face_encoding.tolist())
            with sqlite3.connect(self.config.DB_NAME) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO users (name, encoding) VALUES (?, ?)",
                    (name, encoding_str),
                )
                conn.commit()
            self.log_info(f"User '{name}' registered successfully.")
            return True
        except Exception as e:
            self.log_error(f"Failed to register user '{name}': {e}")
            return False

    def get_all_users(self) -> Tuple[List[int], List[str], List[np.ndarray]]:
        """Load all registered users with their face encodings.

        Returns:
            Tuple of (user_ids, names, face_encodings)
        """
        user_ids = []
        names = []
        encodings = []

        try:
            with sqlite3.connect(self.config.DB_NAME) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id, name, encoding FROM users")
                for row in cursor.fetchall():
                    user_ids.append(row[0])
                    names.append(row[1])
                    encodings.append(np.array(json.loads(row[2])))
            self.log_info(f"Loaded {len(user_ids)} users from database.")
        except Exception as e:
            self.log_error(f"Failed to load users: {e}")

        return user_ids, names, encodings

    def mark_attendance(self, user_id: int, session: str) -> bool:
        """Mark attendance for a user.

        Args:
            user_id: User ID
            session: Session name ("Morning", "Afternoon", etc.)

        Returns:
            True if marked successfully, False if duplicate or error
        """
        try:
            now = datetime.now()
            with sqlite3.connect(self.config.DB_NAME) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """INSERT INTO attendance (user_id, date, time, session)
                       VALUES (?, ?, ?, ?)""",
                    (user_id, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), session),
                )
                conn.commit()
            self.log_info(f"Attendance marked for user_id {user_id} in {session}.")
            return True
        except sqlite3.IntegrityError:
            # Duplicate entry for this user/date/session
            return False
        except Exception as e:
            self.log_error(f"Failed to mark attendance: {e}")
            return False

    def flag_behavior(self, user_id: int, infraction: str) -> bool:
        """Log a behavioral infraction for a user.

        Args:
            user_id: User ID
            infraction: Type of infraction (e.g., "Mobile Phone Use")

        Returns:
            True if logged successfully, False if duplicate or error
        """
        try:
            now = datetime.now()
            with sqlite3.connect(self.config.DB_NAME) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """INSERT INTO behavior_logs (user_id, date, time, infraction)
                       VALUES (?, ?, ?, ?)""",
                    (user_id, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), infraction),
                )
                conn.commit()
            self.log_info(f"Behavior logged for user_id {user_id}: {infraction}")
            return True
        except sqlite3.IntegrityError:
            # Duplicate entry for this user/date/infraction
            return False
        except Exception as e:
            self.log_error(f"Failed to log behavior: {e}")
            return False

    def get_attendance_report(self, date: str) -> List[dict]:
        """Get attendance report for a specific date.

        Args:
            date: Date in format "YYYY-MM-DD"

        Returns:
            List of attendance records
        """
        try:
            with sqlite3.connect(self.config.DB_NAME) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute(
                    """SELECT u.name, a.session, a.time
                       FROM attendance a
                       JOIN users u ON a.user_id = u.id
                       WHERE a.date = ?
                       ORDER BY a.time""",
                    (date,),
                )
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            self.log_error(f"Failed to get attendance report: {e}")
            return []

    def execute(self, *args, **kwargs):
        """Database agent doesn't have a main execute method.
        
        Use specific methods like register_user(), mark_attendance(), etc.
        """
        raise NotImplementedError("Use specific database methods instead.")
