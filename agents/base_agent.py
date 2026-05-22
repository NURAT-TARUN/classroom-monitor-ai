"""
Base Agent class for classroom monitor agents.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict
import logging
from agents.config import AgentConfig


class BaseAgent(ABC):
    """Abstract base class for all agents."""

    def __init__(self, config: AgentConfig = None):
        """Initialize agent with configuration.

        Args:
            config: AgentConfig instance. Uses defaults if None.
        """
        self.config = config or AgentConfig()
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(self.config.LOG_LEVEL)
        self._initialize()

    @abstractmethod
    def _initialize(self) -> None:
        """Initialize agent-specific resources.
        
        Override in subclasses to setup models, connections, etc.
        """
        pass

    @abstractmethod
    def execute(self, *args, **kwargs) -> Any:
        """Execute the agent's main task.
        
        Override in subclasses with specific logic.
        """
        pass

    def cleanup(self) -> None:
        """Cleanup resources. Override in subclasses if needed."""
        self.logger.info(f"{self.__class__.__name__} cleanup completed.")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.cleanup()

    def log_info(self, message: str) -> None:
        """Log info message."""
        self.logger.info(message)

    def log_warning(self, message: str) -> None:
        """Log warning message."""
        self.logger.warning(message)

    def log_error(self, message: str) -> None:
        """Log error message."""
        self.logger.error(message)
