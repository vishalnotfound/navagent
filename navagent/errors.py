"""Exception types shared across the agent."""


class NavAgentError(Exception):
    """Base class for all agent errors."""


class MalformedInputError(NavAgentError):
    """The scene, session or request cannot be used as given."""


class ToolInputError(NavAgentError):
    """A tool was called with invalid arguments. Reported back to the LLM, never retried."""


class ToolExecutionError(NavAgentError):
    """A tool failed while running. The agent retries it a bounded number of times."""


class SimulatedToolFailure(ToolExecutionError):
    """A failure injected on purpose (tests and demos)."""


class LLMError(NavAgentError):
    """The language model could not be reached, is misconfigured, or answered unusably."""
