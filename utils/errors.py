"""
MARK-3 Custom Exceptions
========================
A small, typed exception hierarchy so errors can be caught precisely
at each layer of the Brain.
"""


class MARK3Error(Exception):
    """Base exception for all MARK-3 errors."""


class ConfigurationError(MARK3Error):
    """Raised when configuration is missing or invalid."""


class ProviderError(MARK3Error):
    """Raised when an AI provider fails or is unavailable."""


class IntentClassificationError(MARK3Error):
    """Raised when intent classification fails."""


class ToolError(MARK3Error):
    """Base exception for tool-related errors."""


class ToolNotFoundError(ToolError):
    """Raised when the AI requests a tool that is not registered."""


class ToolValidationError(ToolError):
    """Raised when tool arguments fail schema validation."""


class OrchestrationError(MARK3Error):
    """Raised when the central orchestrator cannot complete a request."""
