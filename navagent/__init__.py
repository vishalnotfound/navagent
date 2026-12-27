"""NavAgent: plain-language 3D route planning for drones.

A planner model (built in, local or hosted) reads the request and picks tools;
route generation, validation, metrics, ranking and infeasibility proofs are
deterministic code in this package.
"""

__version__ = "1.1.0"
SCHEMA_VERSION = "1.1"
MAX_TOOL_RETRIES = 3
