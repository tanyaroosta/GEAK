"""OpenAI-compatible chat-completions model implementation."""

import json
import logging
import os

import httpx
import openai
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from minisweagent.models.amd_base import AmdLlmModelBase, AmdLlmModelConfig, logger
from minisweagent.models.utils.cache_control import set_cache_control

CACHE_CONTROL_EPHEMERAL = {"type": "ephemeral"}


def convert_tools_to_openai_chat(tools: list[dict], *, tool_cache_control: bool = False) -> list[dict]:
    """Normalize tool definitions to OpenAI chat-completions format.

    When *tool_cache_control* is True, the last tool gets Anthropic-style
    ``cache_control`` (SaFE / Claude OpenAI-compatible path).
    """
    converted: list[dict] = []
    for tool in tools:
        function = tool.get("function", tool)
        name = function.get("name")
        if not name:
            continue
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": function.get("description", ""),
                    "parameters": function.get(
                        "parameters",
                        {
                            "type": "object",
                            "properties": {},
                            "required": [],
                        },
                    ),
                },
            }
        )
    if tool_cache_control and converted:
        converted[-1]["cache_control"] = CACHE_CONTROL_EPHEMERAL
    return converted


class AmdOpenAIModel(AmdLlmModelBase):
    """OpenAI-compatible chat completions model via the AMD proxy."""

    def __init__(self, config: AmdLlmModelConfig | None = None, **kwargs):
        if config is None:
            config = AmdLlmModelConfig(**kwargs)
        elif kwargs:
            raise TypeError("Pass either config or keyword arguments, not both")
        super().__init__(config)
        logger.info(
            "AmdOpenAIModel cache config: set_cache_control=%r tool_cache_control=%s model_name=%s",
            self.config.set_cache_control,
            self.config.tool_cache_control,
            self.config.model_name,
        )

    def _init_client(self):
        api_key = self._get_api_key()
        base_url = self.config.base_url or f"https://llm-api.amd.com/openai/{self.config.model_name}"
        client_kwargs = {
            "api_key": api_key,
            "base_url": base_url,
        }
        # ``AmdLlmModelConfig.ssl_verify`` is a ``bool`` (default ``False``), never ``Optional`` —
        # an ``is not None`` check would always be true for ``False``. Always pin TLS verify on
        # ``httpx`` so Core42 / corporate proxies match ``litellm_model`` / geak.yaml behaviour.
        client_kwargs["http_client"] = httpx.Client(verify=self.config.ssl_verify)
        self.client = openai.OpenAI(**client_kwargs)

    # ------------------------------------------------------------------
    # Message conversion
    # ------------------------------------------------------------------

    def format_messages(self, messages: list[dict]) -> list[dict]:
        """Convert standard messages to OpenAI chat-completions format.

        Handles:
        - assistant messages with ``tool_calls`` → OpenAI ``tool_calls`` arrays
        - tool result messages → ``role: tool`` messages
        """
        formatted: list[dict] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "tool":
                tool_msg = {
                    "role": "tool",
                    "content": content,
                    "tool_call_id": msg.get("tool_call_id", ""),
                }
                if msg.get("name"):
                    tool_msg["name"] = msg["name"]
                formatted.append(tool_msg)
            elif role == "assistant" and msg.get("tool_calls"):
                raw_tool_calls = msg["tool_calls"]
                tool_calls = raw_tool_calls if isinstance(raw_tool_calls, list) else [raw_tool_calls]
                formatted_tool_calls = []
                for tool_info in tool_calls:
                    function = dict(tool_info.get("function", {}))
                    args = function.get("arguments")
                    if isinstance(args, dict):
                        function["arguments"] = json.dumps(args)
                    elif args is None:
                        function["arguments"] = "{}"
                    elif not isinstance(args, str):
                        function["arguments"] = str(args)
                    formatted_tool_calls.append(
                        {
                            "id": tool_info.get("id", ""),
                            "type": "function",
                            "function": function,
                        }
                    )
                formatted.append(
                    {
                        "role": "assistant",
                        "content": content or None,
                        "tool_calls": formatted_tool_calls,
                    }
                )
            else:
                formatted.append({"role": role, "content": content})

        return formatted

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    @retry(
        stop=stop_after_attempt(int(os.getenv("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "10"))),
        wait=wait_exponential(multiplier=4, min=4, max=60),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        retry=retry_if_not_exception_type((KeyboardInterrupt, openai.AuthenticationError, openai.NotFoundError)),
    )
    def _query_api(self, messages: list[dict], **kwargs):
        # OpenAI chat-completions parameters supported by the AMD proxy path.
        supported_params = {
            "temperature",
            "max_tokens",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "stop",
            "stream",
            "n",
            "seed",
            "response_format",
            "metadata",
            "tools",
            "tool_choice",
        }

        all_kwargs = self.config.model_kwargs | kwargs
        filtered_kwargs = {k: v for k, v in all_kwargs.items() if k in supported_params}
        filtered_kwargs["tools"] = convert_tools_to_openai_chat(
            self.tools, tool_cache_control=self.config.tool_cache_control
        )
        filtered_kwargs["tool_choice"] = "auto"

        # Claude prompt caching (incl. SaFE LLM Proxy) requires explicit
        # ``cache_control`` on the breakpoint message / tools — repeating the
        # same prompt prefix alone does not enable caching.
        msgs_for_api = messages
        if self.config.set_cache_control:
            msgs_for_api = set_cache_control(messages, mode=self.config.set_cache_control)

        formatted_messages = self.format_messages(msgs_for_api)

        logger.debug("OpenAI formatted messages: %s", formatted_messages)
        response = self.client.chat.completions.create(
            model=self.config.model_name,
            messages=formatted_messages,
            **filtered_kwargs,
        )
        return response

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_response(self, response) -> dict:
        output_dict: dict = {"content": "", "tools": ""}
        try:
            message = response.choices[0].message
            if isinstance(message.content, str):
                output_dict["content"] = message.content
            elif message.content is not None:
                output_dict["content"] = str(message.content)
            tool_calls = getattr(message, "tool_calls", None) or []
            if tool_calls:
                tool_call = tool_calls[0]
                raw_arguments = getattr(tool_call.function, "arguments", "{}")
                arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
                output_dict["tools"] = {
                    "id": getattr(tool_call, "id", ""),
                    "function": {
                        "arguments": arguments,
                        "name": tool_call.function.name,
                    },
                }
        except Exception as e:
            logger.warning(f"Failed to parse openai response content: {e}")
        return output_dict
