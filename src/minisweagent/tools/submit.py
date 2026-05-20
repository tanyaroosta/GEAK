"""Submit tool for completing tasks."""

import json
from typing import Any


class Submitted(Exception):
    """Raised when the agent submits final output and completes the task.

    The first positional argument carries the final payload. Callers that
    need to forward this payload through a string boundary (e.g. the agent
    framework that re-raises a `Submitted(str(e))` wrapper) MUST take care
    to use ``json.dumps`` rather than ``str()`` when the payload is a
    ``list``/``dict`` — otherwise Python's ``repr`` form (single quotes,
    ``True``/``False``/``None``) will be emitted and the downstream JSON
    parser will reject it.
    """

    pass


class SubmitTool:
    """Tool to submit final result and complete the task.

    Although the schema declares ``summary: str``, callers (especially LLM
    tool-call dispatchers that auto-deserialize JSON arguments) may pass a
    ``list`` or ``dict``. We normalize to a JSON string so downstream
    consumers always receive valid JSON instead of Python ``repr``.
    """

    def __call__(self, *, summary: Any = "", **kwargs) -> dict[str, Any]:
        if isinstance(summary, (list, dict)):
            summary = json.dumps(summary, default=str)
        elif not isinstance(summary, str):
            summary = str(summary) if summary is not None else ""
        raise Submitted(summary)
