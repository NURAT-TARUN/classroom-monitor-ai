"""
Classroom Monitor AI - Agents Module

Modular agent-based architecture for classroom monitoring.
Supports face recognition, attendance tracking, and phone detection.
"""

from agents.base_agent import BaseAgent
from agents.database_agent import DatabaseAgent
from agents.detection_agent import DetectionAgent
from agents.attendance_agent import AttendanceAgent
from agents.config import AgentConfig

__all__ = [
    "BaseAgent",
    "DatabaseAgent",
    "DetectionAgent",
    "AttendanceAgent",
    "AgentConfig",
]

__version__ = "1.0.0"
