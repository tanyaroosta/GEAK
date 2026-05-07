import copy
import warnings
from typing import Literal


def _get_content_text(entry: dict) -> str:
    content = entry.get("content", "")
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    assert len(content) == 1, "Expected single message in content"
    return content[0]["text"]


def _clear_cache_control(entry: dict) -> None:
    if isinstance(entry["content"], list):
        assert len(entry["content"]) == 1, "Expected single message in content"
        entry["content"][0].pop("cache_control", None)
    entry.pop("cache_control", None)


def _set_cache_control(entry: dict) -> None:
    """Attach Claude-style ``cache_control`` to the **content part**, not the message root.

    OpenAI-compatible chat-completions clients (and ``maybe_transform`` in the OpenAI
    SDK) drop unknown top-level keys on tool messages. A message-level
    ``cache_control`` on ``role: tool`` therefore never reaches SaFE / LiteLLM; only
    markers on content parts are forwarded.
    """
    if not isinstance(entry["content"], list):
        entry["content"] = [  # type: ignore
            {
                "type": "text",
                "text": _get_content_text(entry),
                "cache_control": {"type": "ephemeral"},
            }
        ]
    else:
        entry["content"][0]["cache_control"] = {"type": "ephemeral"}


def set_cache_control(
    messages: list[dict], *, mode: Literal["default_end"] | None = "default_end", last_n_messages_offset: int = 0
) -> list[dict]:
    """This messages processor adds manual cache control marks to the messages."""
    # ONLY ADD TO THE LAST MESSAGE
    if mode != "default_end":
        raise ValueError(f"Invalid mode: {mode}")
    if last_n_messages_offset:
        warnings.warn("last_n_messages_offset is deprecated and will be removed in the future. It has no effect.")

    messages = copy.deepcopy(messages)
    new_messages = []
    for i_entry, entry in enumerate(reversed(messages)):
        _clear_cache_control(entry)
        if i_entry == 0:
            _set_cache_control(entry)
        new_messages.append(entry)
    return list(reversed(new_messages))
