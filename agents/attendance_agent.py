"""
Attendance Agent for managing attendance tracking.

Handles session detection based on time windows and attendance logging.
"""

from datetime import datetime, time
from typing import Optional, Tuple
from agents.base_agent import BaseAgent
from agents.config import AgentConfig


class AttendanceAgent(BaseAgent):
    """Manages attendance tracking and session detection."""

    def _initialize(self) -> None:
        """Initialize attendance agent."""
        self.log_info("Attendance agent initialized.")

    def get_current_session(self) -> Optional[str]:
        """Determine current session based on system time.

        Returns:
            Session name ("Morning", "Afternoon") or None if outside windows
        """
        now = datetime.now().time()
        morning_start, morning_end = self.config.get_morning_window()
        afternoon_start, afternoon_end = self.config.get_afternoon_window()

        if morning_start <= now <= morning_end:
            return "Morning"
        elif afternoon_start <= now <= afternoon_end:
            return "Afternoon"

        return None

    def is_in_session_window(self, check_time: Optional[time] = None) -> bool:
        """Check if current time is within any attendance window.

        Args:
            check_time: Time to check. Uses current time if None.

        Returns:
            True if within an attendance window, False otherwise
        """
        return self.get_current_session() is not None

    def get_time_to_next_session(self) -> Tuple[Optional[str], Optional[str]]:
        """Calculate time until next attendance session.

        Returns:
            Tuple of (next_session, time_remaining) or (None, None)
        """
        now = datetime.now().time()
        morning_start, morning_end = self.config.get_morning_window()
        afternoon_start, afternoon_end = self.config.get_afternoon_window()

        # Check if we're before morning session
        if now < morning_start:
            time_diff = self._time_diff(now, morning_start)
            return "Morning", time_diff

        # Check if we're between morning and afternoon
        elif now < afternoon_start and now > morning_end:
            time_diff = self._time_diff(now, afternoon_start)
            return "Afternoon", time_diff

        # We're after afternoon session
        else:
            return None, None

    def _time_diff(self, start_time: time, end_time: time) -> str:
        """Calculate time difference between two times.

        Args:
            start_time: Start time
            end_time: End time

        Returns:
            Formatted time difference string
        """
        start_dt = datetime.combine(datetime.today(), start_time)
        end_dt = datetime.combine(datetime.today(), end_time)
        diff = end_dt - start_dt
        hours, remainder = divmod(int(diff.total_seconds()), 3600)
        minutes, _ = divmod(remainder, 60)
        return f"{hours}h {minutes}m"

    def should_mark_attendance(self, user_id: int, db_agent) -> bool:
        """Determine if attendance should be marked for user.

        Args:
            user_id: User ID
            db_agent: DatabaseAgent instance for checking existing records

        Returns:
            True if attendance should be marked, False otherwise
        """
        session = self.get_current_session()
        if not session:
            return False

        # Here you could add additional logic to check if already marked today
        # For now, just return True if in session window
        return True

    def execute(self) -> dict:
        """Execute attendance check.

        Returns:
            Dict with current session info
        """
        session = self.get_current_session()
        in_window = self.is_in_session_window()
        next_session, time_to_next = self.get_time_to_next_session()

        return {
            "current_session": session,
            "in_window": in_window,
            "next_session": next_session,
            "time_to_next": time_to_next,
        }
