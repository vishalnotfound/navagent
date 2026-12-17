"""Autonomous 3D navigation agent.

An LLM plans the task and chooses tools; route generation, validation, metrics,
ranking and feasibility proofs are deterministic code in this package.
"""

__version__ = "1.0.0"
SCHEMA_VERSION = "1.0"
MAX_ATTEMPTS = 12
MAX_TOOL_RETRIES = 3
