"""Exception types shared across the package."""


class NavAgentError(Exception):
    """Base class for all NavAgent errors."""


class MalformedInputError(NavAgentError):
    """The scene, session or request cannot be used as given."""


class ToolInputError(NavAgentError):
    """A tool was called with invalid arguments. Reported back to the model, never retried."""


class LLMError(NavAgentError):
    """The language model could not be reached, is misconfigured, or answered unusably."""


class Cancelled(NavAgentError):
    """The caller no longer wants the result."""
