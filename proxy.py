#!/usr/bin/env python3
"""
Codex Responses API → Chat Completions API proxy.

Converts OpenAI Responses API (POST /v1/responses + WebSocket) to
Chat Completions API format, enabling Codex CLI to work with
OpenAI-compatible providers (One-API, etc.) that only support
/v1/chat/completions.

Usage:
    python proxy.py [--port 15800] [--upstream http://100.111.132.47:15910/v1]
"""

import argparse
import asyncio
import json
import logging
import time
import uuid
from typing import Any

import aiohttp
from aiohttp import web, WSMsgType
import httpx

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("codex-proxy")


# ─── Request Conversion: Responses API → Chat Completions ───────────────────

def convert_request(body: dict) -> dict:
    """Convert a Responses API request to Chat Completions format."""
    messages = []

    # System message from instructions
    instructions = body.get("instructions")
    if instructions:
        messages.append({"role": "system", "content": instructions})

    # Convert input to messages
    input_data = body.get("input", [])
    if isinstance(input_data, str):
        messages.append({"role": "user", "content": input_data})
    elif isinstance(input_data, list):
        _convert_input_items(input_data, messages)

    # Build chat completions request
    cc_req: dict[str, Any] = {
        "model": body.get("model", "gpt-4.1"),
        "messages": messages,
        "stream": True,
    }

    # Map parameters
    if "temperature" in body:
        cc_req["temperature"] = body["temperature"]
    if "top_p" in body:
        cc_req["top_p"] = body["top_p"]
    if "max_output_tokens" in body:
        cc_req["max_tokens"] = body["max_output_tokens"]

    # Tools
    tools = body.get("tools")
    if tools:
        cc_tools = _convert_tools(tools)
        if cc_tools:
            cc_req["tools"] = cc_tools

    # Tool choice
    tool_choice = body.get("tool_choice")
    if tool_choice:
        cc_req["tool_choice"] = tool_choice

    # Reasoning / thinking (for o-series models)
    reasoning = body.get("reasoning")
    if reasoning:
        # Some providers support this as extended_thinking or reasoning_effort
        effort = reasoning.get("effort")
        if effort:
            cc_req["reasoning_effort"] = effort

    return cc_req


def _convert_input_items(items: list, messages: list):
    """Convert Responses API input items to chat messages."""
    # Collect consecutive function_call items to attach to assistant message
    pending_tool_calls = []

    for item in items:
        if isinstance(item, str):
            messages.append({"role": "user", "content": item})
            continue

        item_type = item.get("type", item.get("role", ""))

        if item_type in ("message", ""):
            role = item.get("role", "user")
            content = item.get("content", "")
            # Content can be a list of content parts
            if isinstance(content, list):
                text_parts = []
                for part in content:
                    if isinstance(part, str):
                        text_parts.append(part)
                    elif isinstance(part, dict):
                        part_type = part.get("type", "")
                        if part_type in ("output_text", "input_text", "text"):
                            text_parts.append(part.get("text", ""))
                        elif part_type == "refusal":
                            text_parts.append(part.get("refusal", ""))
                content = "\n".join(text_parts) if text_parts else ""
            
            if role == "assistant" and pending_tool_calls:
                # Flush pending tool calls with this assistant message
                msg = {"role": "assistant", "content": content or None}
                msg["tool_calls"] = pending_tool_calls
                messages.append(msg)
                pending_tool_calls = []
            else:
                if pending_tool_calls:
                    # Flush orphan tool calls
                    messages.append({
                        "role": "assistant",
                        "content": None,
                        "tool_calls": pending_tool_calls,
                    })
                    pending_tool_calls = []
                messages.append({"role": role, "content": content})

        elif item_type == "function_call":
            # Accumulate as tool_call on assistant message
            fn_name = item.get("name", "") or item.get("function", {}).get("name", "") or "unknown"
            tc = {
                "id": item.get("call_id", f"call_{uuid.uuid4().hex[:8]}"),
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": item.get("arguments", ""),
                },
            }
            pending_tool_calls.append(tc)

        elif item_type == "function_call_output":
            # Flush any pending tool calls first
            if pending_tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": pending_tool_calls,
                })
                pending_tool_calls = []
            messages.append({
                "role": "tool",
                "tool_call_id": item.get("call_id", ""),
                "content": item.get("output", ""),
            })

        elif item_type in ("user", "system", "developer"):
            role = item_type if item_type != "developer" else "system"
            content = item.get("content", "")
            if isinstance(content, list):
                text_parts = []
                for part in content:
                    if isinstance(part, str):
                        text_parts.append(part)
                    elif isinstance(part, dict):
                        part_type = part.get("type", "")
                        if part_type in ("input_text", "text"):
                            text_parts.append(part.get("text", ""))
                content = "\n".join(text_parts) if text_parts else ""
            messages.append({"role": role, "content": content})

        elif item_type == "assistant":
            content = item.get("content", "")
            if isinstance(content, list):
                text_parts = []
                tc_list = []
                for part in content:
                    if isinstance(part, dict):
                        part_type = part.get("type", "")
                        if part_type in ("output_text", "text"):
                            text_parts.append(part.get("text", ""))
                        elif part_type == "function_call":
                            tc_list.append({
                                "id": part.get("call_id", f"call_{uuid.uuid4().hex[:8]}"),
                                "type": "function",
                                "function": {
                                    "name": part.get("name", ""),
                                    "arguments": part.get("arguments", ""),
                                },
                            })
                msg: dict[str, Any] = {"role": "assistant"}
                msg["content"] = "\n".join(text_parts) if text_parts else None
                if tc_list:
                    msg["tool_calls"] = tc_list
                messages.append(msg)
            else:
                messages.append({"role": "assistant", "content": content})

    # Flush remaining tool calls
    if pending_tool_calls:
        messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": pending_tool_calls,
        })


def _convert_tools(tools: list) -> list:
    """Convert Responses API tools to Chat Completions format."""
    cc_tools = []
    for tool in tools:
        tool_type = tool.get("type", "")
        if tool_type == "function":
            cc_tools.append({
                "type": "function",
                "function": {
                    "name": tool.get("name", ""),
                    "description": tool.get("description", ""),
                    "parameters": tool.get("parameters", {}),
                },
            })
        # Skip non-function tools (web_search, file_search, etc.)
    return cc_tools


# ─── Request Conversion: Anthropic Messages → Chat Completions ─────────────

def convert_messages_request(body: dict) -> dict:
    """Convert an Anthropic Messages API request to Chat Completions format."""
    messages = []

    system = body.get("system")
    if system:
        system_text = _convert_anthropic_system(system)
        if system_text:
            messages.append({"role": "system", "content": system_text})

    pending_tool_calls = []

    for msg in body.get("messages", []):
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "assistant":
            assistant_msg: dict[str, Any] = {"role": "assistant"}
            if pending_tool_calls:
                assistant_msg["tool_calls"] = pending_tool_calls
                pending_tool_calls = []
            text_content, tool_calls = _convert_anthropic_content_blocks(content)
            if text_content:
                assistant_msg["content"] = text_content
            else:
                assistant_msg["content"] = None
            if tool_calls:
                assistant_msg.setdefault("tool_calls", [])
                assistant_msg["tool_calls"].extend(tool_calls)
            messages.append(assistant_msg)
            continue

        if pending_tool_calls:
            messages.append({"role": "assistant", "content": None, "tool_calls": pending_tool_calls})
            pending_tool_calls = []

        if role == "user":
            # Check if content contains tool_results (these go as separate tool messages)
            tool_results = _convert_anthropic_tool_results(content)
            if tool_results:
                # If there's also text content alongside tool_results, add it first
                text_content = _convert_anthropic_content_to_text(content)
                if text_content:
                    messages.append({"role": "user", "content": text_content})
                for tool_result in tool_results:
                    messages.append(tool_result)
            else:
                messages.append({"role": "user", "content": _convert_anthropic_content_to_text(content)})
            continue

        tool_results = _convert_anthropic_tool_results(content)
        for tool_result in tool_results:
            messages.append(tool_result)

    if pending_tool_calls:
        messages.append({"role": "assistant", "content": None, "tool_calls": pending_tool_calls})

    cc_req: dict[str, Any] = {
        "model": body.get("model", ""),
        "messages": messages,
        "stream": True,
    }

    if "max_tokens" in body:
        cc_req["max_tokens"] = body["max_tokens"]
    if "temperature" in body:
        cc_req["temperature"] = body["temperature"]

    tools = body.get("tools")
    if tools:
        cc_tools = _convert_anthropic_tools(tools)
        if cc_tools:
            cc_req["tools"] = cc_tools

    return cc_req


def _convert_anthropic_system(system: Any) -> str:
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        text_parts = []
        for part in system:
            if isinstance(part, dict) and part.get("type") == "text":
                text_parts.append(part.get("text", ""))
        return "\n".join(text_parts)
    return ""


def _convert_anthropic_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, str):
                text_parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                text_parts.append(part.get("text", ""))
        return "\n".join(text_parts)
    return ""


def _convert_anthropic_tool_results(content: Any) -> list[dict]:
    if not isinstance(content, list):
        return []

    results = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "tool_result":
            results.append({
                "role": "tool",
                "tool_call_id": part.get("tool_use_id", ""),
                "content": part.get("content", ""),
            })
    return results


def _convert_anthropic_content_blocks(content: Any) -> tuple[str, list[dict]]:
    text_parts = []
    tool_calls = []

    if isinstance(content, str):
        return content, tool_calls

    if isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                text_parts.append(part)
            elif isinstance(part, dict):
                part_type = part.get("type", "")
                if part_type == "text":
                    text_parts.append(part.get("text", ""))
                elif part_type == "tool_use":
                    tool_calls.append({
                        "id": part.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                        "type": "function",
                        "function": {
                            "name": part.get("name", ""),
                            "arguments": json.dumps(part.get("input", {}), ensure_ascii=False),
                        },
                    })

    return "\n".join(text_parts), tool_calls


def _convert_anthropic_tools(tools: list) -> list:
    cc_tools = []
    for tool in tools:
        cc_tools.append({
            "type": "function",
            "function": {
                "name": tool.get("name", ""),
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {}),
            },
        })
    return cc_tools


# ─── Response Conversion: Chat Completions → Anthropic Messages SSE ─────────

class MessagesEventBuilder:
    """Builds Anthropic Messages API SSE events from Chat Completions chunks."""

    def __init__(self, model: str = ""):
        self.message_id = f"msg_{uuid.uuid4().hex[:24]}"
        self.model = model
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self.current_type = None
        self.current_index = 0
        self.tool_calls: dict[int, dict] = {}

    def start(self) -> list[tuple[str, dict]]:
        return [
            ("message_start", {
                "type": "message_start",
                "message": {
                    "id": self.message_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": self.model,
                    "stop_reason": None,
                    "usage": self.usage,
                },
            }),
        ]

    def process_chunk(self, chunk: dict) -> list[tuple[str, dict]]:
        events = []
        if "model" in chunk:
            self.model = chunk["model"]

        choices = chunk.get("choices", [])
        if not choices:
            if "usage" in chunk:
                self.usage["input_tokens"] = chunk["usage"].get("prompt_tokens", 0)
                self.usage["output_tokens"] = chunk["usage"].get("completion_tokens", 0)
            return events

        choice = choices[0]
        delta = choice.get("delta", {})
        finish_reason = choice.get("finish_reason")

        content = delta.get("content")
        if content is not None:
            if self.current_type != "text":
                self.current_type = "text"
                self.current_index += 1
                events.append(("content_block_start", {
                    "type": "content_block_start",
                    "index": self.current_index - 1,
                    "content_block": {"type": "text", "text": ""},
                }))
            events.append(("content_block_delta", {
                "type": "content_block_delta",
                "index": self.current_index - 1,
                "delta": {"type": "text_delta", "text": content},
            }))

        tool_calls = delta.get("tool_calls")
        if tool_calls:
            for tc in tool_calls:
                idx = tc.get("index", 0)
                tc_id = tc.get("id")
                tc_name = tc.get("function", {}).get("name", "")
                args_delta = tc.get("function", {}).get("arguments", "")

                if idx not in self.tool_calls and not tc_id and not tc_name:
                    if self.tool_calls:
                        idx = max(self.tool_calls.keys())

                if idx not in self.tool_calls:
                    if self.current_type == "text":
                        events.append(("content_block_stop", {
                            "type": "content_block_stop",
                            "index": self.current_index - 1,
                        }))
                    self.current_type = "tool_use"
                    self.tool_calls[idx] = {
                        "id": tc_id or f"call_{uuid.uuid4().hex[:8]}",
                        "name": tc_name,
                        "input": "",
                    }
                    events.append(("content_block_start", {
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": self.tool_calls[idx]["id"],
                            "name": tc_name,
                            "input": {},
                        },
                    }))
                else:
                    if tc_name and not self.tool_calls[idx]["name"]:
                        self.tool_calls[idx]["name"] = tc_name
                    if tc_id and self.tool_calls[idx]["id"].startswith("call_"):
                        self.tool_calls[idx]["id"] = tc_id

                if args_delta:
                    self.tool_calls[idx]["input"] += args_delta
                    events.append(("content_block_delta", {
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {"type": "input_json_delta", "partial_json": args_delta},
                    }))

        if finish_reason:
            if self.current_type == "text":
                events.append(("content_block_stop", {
                    "type": "content_block_stop",
                    "index": self.current_index - 1,
                }))
            elif self.current_type == "tool_use":
                for idx in sorted(self.tool_calls.keys()):
                    events.append(("content_block_stop", {
                        "type": "content_block_stop",
                        "index": idx,
                    }))
            events.append(("message_delta", {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": self.usage.get("output_tokens", 0)},
            }))
            events.append(("message_stop", {"type": "message_stop"}))

        return events


# ─── Response Conversion: Chat Completions → Responses API Events ───────────

class ResponsesEventBuilder:
    """Builds Responses API SSE events from Chat Completions streaming chunks."""

    def __init__(self, response_id: str = None):
        self.response_id = response_id or f"resp_{uuid.uuid4().hex[:24]}"
        self.item_id = f"item_{uuid.uuid4().hex[:24]}"
        self.output_index = 0
        self.content_index = 0
        self.text_buffer = ""
        self.tool_calls: dict[int, dict] = {}  # index -> {id, name, arguments}
        self.current_type = None  # "text" or "tool_call"
        self.events: list[tuple[str, dict]] = []
        self.model = ""
        self.usage = None

    def start(self) -> list[tuple[str, dict]]:
        """Generate initial events."""
        return [
            ("response.created", {
                "type": "response.created",
                "response": self._response_obj("in_progress"),
            }),
            ("response.in_progress", {
                "type": "response.in_progress",
                "response": self._response_obj("in_progress"),
            }),
        ]

    def process_chunk(self, chunk: dict) -> list[tuple[str, dict]]:
        """Process a Chat Completions chunk and return Responses API events."""
        events = []
        
        if "model" in chunk:
            self.model = chunk["model"]

        choices = chunk.get("choices", [])
        if not choices:
            # Usage chunk (some providers send it separately)
            if "usage" in chunk:
                self.usage = chunk["usage"]
            return events

        choice = choices[0]
        delta = choice.get("delta", {})
        finish_reason = choice.get("finish_reason")

        # Handle content (text output)
        content = delta.get("content")
        if content is not None:
            if self.current_type != "text":
                # Start new text output item
                self.current_type = "text"
                self.item_id = f"item_{uuid.uuid4().hex[:24]}"
                events.append(("response.output_item.added", {
                    "type": "response.output_item.added",
                    "output_index": self.output_index,
                    "item": {
                        "id": self.item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                }))
                events.append(("response.content_part.added", {
                    "type": "response.content_part.added",
                    "item_id": self.item_id,
                    "output_index": self.output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": ""},
                }))

            self.text_buffer += content
            events.append(("response.output_text.delta", {
                "type": "response.output_text.delta",
                "item_id": self.item_id,
                "output_index": self.output_index,
                "content_index": 0,
                "delta": content,
            }))

        # Handle tool calls
        tool_calls = delta.get("tool_calls")
        if tool_calls:
            for tc in tool_calls:
                idx = tc.get("index", 0)
                tc_id = tc.get("id")
                tc_name = tc.get("function", {}).get("name", "")
                args_delta = tc.get("function", {}).get("arguments", "")

                # Workaround for One-API bug: when a new index appears without
                # id/name, it's actually a continuation of the previous tool_call
                if idx not in self.tool_calls and not tc_id and not tc_name:
                    # Find the last known tool_call to append arguments to
                    if self.tool_calls:
                        last_idx = max(self.tool_calls.keys())
                        idx = last_idx  # Remap to the real tool call
                    else:
                        # No previous tool call, create one with placeholder
                        tc_id = f"call_{uuid.uuid4().hex[:8]}"

                if idx not in self.tool_calls:
                    # New tool call - close text if open
                    if self.current_type == "text":
                        events.extend(self._close_text_item())
                    
                    self.current_type = "tool_call"
                    if not tc_id:
                        tc_id = f"call_{uuid.uuid4().hex[:8]}"
                    self.tool_calls[idx] = {
                        "id": tc_id,
                        "name": tc_name,
                        "arguments": "",
                        "name_emitted": False,
                    }
                    self.item_id = f"item_{uuid.uuid4().hex[:24]}"
                    self.tool_calls[idx]["item_id"] = self.item_id
                    
                    # Only emit output_item.added if we have the name
                    if tc_name:
                        self.tool_calls[idx]["name_emitted"] = True
                        events.append(("response.output_item.added", {
                            "type": "response.output_item.added",
                            "output_index": self.output_index,
                            "item": {
                                "id": self.item_id,
                                "type": "function_call",
                                "status": "in_progress",
                                "name": tc_name,
                                "call_id": tc_id,
                                "arguments": "",
                            },
                        }))
                else:
                    # Update name/id if they arrive in a later chunk
                    if tc_name and not self.tool_calls[idx]["name"]:
                        self.tool_calls[idx]["name"] = tc_name
                    if tc_id and self.tool_calls[idx]["id"].startswith("call_") and len(self.tool_calls[idx]["id"]) < 20:
                        self.tool_calls[idx]["id"] = tc_id

                # Emit output_item.added if name just became available
                if self.tool_calls[idx]["name"] and not self.tool_calls[idx]["name_emitted"]:
                    self.tool_calls[idx]["name_emitted"] = True
                    events.append(("response.output_item.added", {
                        "type": "response.output_item.added",
                        "output_index": self.output_index,
                        "item": {
                            "id": self.tool_calls[idx]["item_id"],
                            "type": "function_call",
                            "status": "in_progress",
                            "name": self.tool_calls[idx]["name"],
                            "call_id": self.tool_calls[idx]["id"],
                            "arguments": "",
                        },
                    }))

                # Accumulate arguments
                if args_delta:
                    self.tool_calls[idx]["arguments"] += args_delta
                    events.append(("response.function_call_arguments.delta", {
                        "type": "response.function_call_arguments.delta",
                        "item_id": self.tool_calls[idx].get("item_id", self.item_id),
                        "output_index": self.output_index,
                        "delta": args_delta,
                    }))

        # Handle reasoning/thinking content
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if reasoning:
            # Some providers include reasoning - we can pass it through
            # as a reasoning summary event (Codex understands these)
            pass  # TODO: implement if needed

        # Handle finish
        if finish_reason:
            events.extend(self._finish(finish_reason))

        return events

    def _close_text_item(self) -> list[tuple[str, dict]]:
        """Close the current text output item."""
        events = []
        events.append(("response.output_text.done", {
            "type": "response.output_text.done",
            "item_id": self.item_id,
            "output_index": self.output_index,
            "content_index": 0,
            "text": self.text_buffer,
        }))
        events.append(("response.content_part.done", {
            "type": "response.content_part.done",
            "item_id": self.item_id,
            "output_index": self.output_index,
            "content_index": 0,
            "part": {"type": "output_text", "text": self.text_buffer},
        }))
        events.append(("response.output_item.done", {
            "type": "response.output_item.done",
            "output_index": self.output_index,
            "item": {
                "id": self.item_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": self.text_buffer}],
            },
        }))
        self.output_index += 1
        self.text_buffer = ""
        return events

    def _finish(self, finish_reason: str) -> list[tuple[str, dict]]:
        """Generate completion events."""
        events = []

        # Close open text item
        if self.current_type == "text" and self.text_buffer:
            events.extend(self._close_text_item())

        # Close open tool calls
        if self.current_type == "tool_call":
            for idx, tc in self.tool_calls.items():
                events.append(("response.function_call_arguments.done", {
                    "type": "response.function_call_arguments.done",
                    "item_id": tc.get("item_id", self.item_id),
                    "output_index": self.output_index,
                    "arguments": tc["arguments"],
                }))
                events.append(("response.output_item.done", {
                    "type": "response.output_item.done",
                    "output_index": self.output_index,
                    "item": {
                        "id": tc.get("item_id", self.item_id),
                        "type": "function_call",
                        "status": "completed",
                        "name": tc["name"],
                        "call_id": tc["id"],
                        "arguments": tc["arguments"],
                    },
                }))
                self.output_index += 1

        # Final response.completed
        status = "completed" if finish_reason == "stop" else "completed"
        events.append(("response.completed", {
            "type": "response.completed",
            "response": self._response_obj(status),
        }))

        return events

    def _response_obj(self, status: str) -> dict:
        """Build a response object."""
        resp = {
            "id": self.response_id,
            "object": "response",
            "status": status,
            "model": self.model,
            "output": [],
        }
        if self.usage:
            resp["usage"] = {
                "input_tokens": self.usage.get("prompt_tokens", 0),
                "output_tokens": self.usage.get("completion_tokens", 0),
                "total_tokens": self.usage.get("total_tokens", 0),
            }
        return resp


# ─── HTTP Handler: POST /v1/responses ───────────────────────────────────────

async def handle_responses_post(request: web.Request) -> web.StreamResponse:
    """Handle POST /v1/responses - convert and proxy to chat completions."""
    upstream_url = request.app["upstream_url"]
    api_key = request.headers.get("Authorization", "").replace("Bearer ", "")
    
    # If no API key in header, use configured default
    if not api_key:
        api_key = request.app.get("api_key", "")

    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    log.info(f"POST /v1/responses model={body.get('model')} input_items={len(body.get('input', []))}")

    # Convert request
    cc_request = convert_request(body)
    
    log.debug(f"Converted request: model={cc_request['model']} messages={len(cc_request['messages'])}")

    # Forward to upstream as streaming chat completions
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    builder = ResponsesEventBuilder()

    # Check if client wants streaming
    if body.get("stream", True):
        response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
        await response.prepare(request)

        # Send initial events
        for event_type, event_data in builder.start():
            await _send_sse(response, event_type, event_data)

        # Stream from upstream
        try:
            async with httpx.AsyncClient(timeout=300.0) as client:
                async with client.stream(
                    "POST",
                    f"{upstream_url}/chat/completions",
                    json=cc_request,
                    headers=headers,
                ) as upstream_resp:
                    if upstream_resp.status_code != 200:
                        error_body = await upstream_resp.aread()
                        log.error(f"Upstream error {upstream_resp.status_code}: {error_body[:500]}")
                        # Send error as completed with error
                        error_event = ("response.failed", {
                            "type": "response.failed",
                            "response": {
                                "id": builder.response_id,
                                "object": "response",
                                "status": "failed",
                                "error": {
                                    "type": "upstream_error",
                                    "message": error_body.decode()[:200],
                                },
                            },
                        })
                        await _send_sse(response, *error_event)
                        return response

                    async for line in upstream_resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:]
                        if data_str.strip() == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        events = builder.process_chunk(chunk)
                        for event_type, event_data in events:
                            await _send_sse(response, event_type, event_data)

        except Exception as e:
            log.error(f"Upstream streaming error: {e}")
            error_event = ("response.failed", {
                "type": "response.failed",
                "response": {
                    "id": builder.response_id,
                    "object": "response",
                    "status": "failed",
                    "error": {"type": "proxy_error", "message": str(e)},
                },
            })
            await _send_sse(response, *error_event)

        return response
    else:
        # Non-streaming (rare for Codex but handle it)
        cc_request["stream"] = False
        async with httpx.AsyncClient(timeout=300.0) as client:
            resp = await client.post(
                f"{upstream_url}/chat/completions",
                json=cc_request,
                headers=headers,
            )
            if resp.status_code != 200:
                return web.json_response(
                    {"error": resp.text[:500]}, status=resp.status_code
                )
            cc_resp = resp.json()

        # Convert to Responses API format
        response_obj = _convert_non_streaming_response(cc_resp)
        return web.json_response(response_obj)


def _convert_non_streaming_response(cc_resp: dict) -> dict:
    """Convert a non-streaming chat completions response to Responses API format."""
    resp_id = f"resp_{uuid.uuid4().hex[:24]}"
    output = []
    
    choices = cc_resp.get("choices", [])
    if choices:
        choice = choices[0]
        message = choice.get("message", {})
        content = message.get("content", "")
        tool_calls = message.get("tool_calls", [])

        if content:
            output.append({
                "id": f"item_{uuid.uuid4().hex[:24]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": content}],
            })

        for tc in tool_calls:
            output.append({
                "id": f"item_{uuid.uuid4().hex[:24]}",
                "type": "function_call",
                "status": "completed",
                "name": tc["function"]["name"],
                "call_id": tc["id"],
                "arguments": tc["function"]["arguments"],
            })

    usage = cc_resp.get("usage", {})
    return {
        "id": resp_id,
        "object": "response",
        "status": "completed",
        "model": cc_resp.get("model", ""),
        "output": output,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
    }


async def _send_sse(response: web.StreamResponse, event_type: str, data: dict):
    """Send an SSE event."""
    payload = f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
    await response.write(payload.encode())


# ─── HTTP Handler: POST /v1/messages ────────────────────────────────────────

async def handle_messages_post(request: web.Request) -> web.StreamResponse:
    """Handle POST /v1/messages - convert and proxy Anthropic Messages API."""
    upstream_url = request.app["upstream_url"]
    api_key = request.headers.get("x-api-key", "")
    if not api_key:
        auth = request.headers.get("Authorization", "")
        api_key = auth.replace("Bearer ", "") if auth else ""
    if not api_key:
        api_key = request.app.get("api_key", "")

    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    log.info(f"POST /v1/messages model={body.get('model')} messages={len(body.get('messages', []))}")

    cc_request = convert_messages_request(body)
    log.debug(f"Converted messages request: model={cc_request['model']} messages={len(cc_request['messages'])}")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    builder = MessagesEventBuilder(model=cc_request.get("model", ""))

    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
    await response.prepare(request)

    for event_type, event_data in builder.start():
        await _send_sse(response, event_type, event_data)

    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            async with client.stream(
                "POST",
                f"{upstream_url}/chat/completions",
                json=cc_request,
                headers=headers,
            ) as upstream_resp:
                if upstream_resp.status_code != 200:
                    error_body = await upstream_resp.aread()
                    log.error(f"Upstream error {upstream_resp.status_code}: {error_body[:500]}")
                    await _send_sse(response, "message_delta", {
                        "type": "message_delta",
                        "delta": {"stop_reason": "error"},
                        "usage": {"output_tokens": 0},
                    })
                    await _send_sse(response, "message_stop", {"type": "message_stop"})
                    return response

                async for line in upstream_resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    events = builder.process_chunk(chunk)
                    for event_type, event_data in events:
                        await _send_sse(response, event_type, event_data)

    except Exception as e:
        log.error(f"Messages upstream error: {e}")
        await _send_sse(response, "message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": "error"},
            "usage": {"output_tokens": 0},
        })
        await _send_sse(response, "message_stop", {"type": "message_stop"})

    return response


# ─── WebSocket Handler: /v1/responses ───────────────────────────────────────

async def handle_responses_ws(request: web.Request) -> web.WebSocketResponse:
    """Handle WebSocket /v1/responses - Codex's primary transport."""
    ws = web.WebSocketResponse()
    await ws.prepare(request)

    upstream_url = request.app["upstream_url"]
    # Get API key from query params or app config
    api_key = request.query.get("api_key", "")
    if not api_key:
        # Try from Authorization header (some clients send it)
        auth = request.headers.get("Authorization", "")
        api_key = auth.replace("Bearer ", "") if auth else ""
    if not api_key:
        api_key = request.app.get("api_key", "")

    log.info("WebSocket connection established")

    async for msg in ws:
        if msg.type == WSMsgType.TEXT:
            try:
                body = json.loads(msg.data)
            except json.JSONDecodeError:
                await ws.send_json({"error": "Invalid JSON"})
                continue

            req_type = body.get("type", "")
            
            if req_type == "response.create":
                # Extract the actual request from the wrapper
                resp_body = body.get("response", body)
                log.info(f"WS response.create model={resp_body.get('model')}")
                
                # Debug: log input structure
                input_items = resp_body.get("input", [])
                if isinstance(input_items, list):
                    for i, item in enumerate(input_items):
                        if isinstance(item, dict):
                            log.debug(f"  input[{i}] type={item.get('type', item.get('role','?'))} name={item.get('name','-')}")
                
                cc_request = convert_request(resp_body)
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                }

                builder = ResponsesEventBuilder()

                # Send initial events
                for event_type, event_data in builder.start():
                    await ws.send_json(event_data)

                # Stream from upstream
                try:
                    async with httpx.AsyncClient(timeout=300.0) as client:
                        async with client.stream(
                            "POST",
                            f"{upstream_url}/chat/completions",
                            json=cc_request,
                            headers=headers,
                        ) as upstream_resp:
                            if upstream_resp.status_code != 200:
                                error_body = await upstream_resp.aread()
                                log.error(f"Upstream error: {error_body[:500]}")
                                await ws.send_json({
                                    "type": "response.failed",
                                    "response": {
                                        "id": builder.response_id,
                                        "status": "failed",
                                        "error": {
                                            "type": "upstream_error",
                                            "message": error_body.decode()[:200],
                                        },
                                    },
                                })
                                continue

                            async for line in upstream_resp.aiter_lines():
                                if not line.startswith("data: "):
                                    continue
                                data_str = line[6:]
                                if data_str.strip() == "[DONE]":
                                    break
                                try:
                                    chunk = json.loads(data_str)
                                except json.JSONDecodeError:
                                    continue

                                events = builder.process_chunk(chunk)
                                for event_type, event_data in events:
                                    await ws.send_json(event_data)

                    # If any tool calls never got a name, log warning
                    for idx, tc in builder.tool_calls.items():
                        if not tc.get("name"):
                            log.warning(f"Tool call idx={idx} id={tc['id']} has empty name after stream completed")

                except Exception as e:
                    log.error(f"WS upstream error: {e}")
                    await ws.send_json({
                        "type": "response.failed",
                        "response": {
                            "id": builder.response_id,
                            "status": "failed",
                            "error": {"type": "proxy_error", "message": str(e)},
                        },
                    })

            elif req_type == "session.update":
                # Acknowledge session updates (Codex sends these for config)
                await ws.send_json({
                    "type": "session.updated",
                    "session": body.get("session", {}),
                })

            else:
                log.warning(f"Unknown WS message type: {req_type}")

        elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
            break

    log.info("WebSocket connection closed")
    return ws


# ─── Health / Models endpoints ──────────────────────────────────────────────

async def handle_models(request: web.Request) -> web.Response:
    """Proxy /v1/models to upstream."""
    upstream_url = request.app["upstream_url"]
    api_key = request.app.get("api_key", "")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(f"{upstream_url}/models", headers=headers)
        return web.json_response(resp.json(), status=resp.status_code)


async def handle_health(request: web.Request) -> web.Response:
    """Health check endpoint."""
    return web.json_response({"status": "ok", "proxy": "codex-responses-to-chat"})


# ─── App Setup ──────────────────────────────────────────────────────────────

def create_app(upstream_url: str, api_key: str = "") -> web.Application:
    app = web.Application()
    app["upstream_url"] = upstream_url.rstrip("/")
    app["api_key"] = api_key

    # Routes
    app.router.add_get("/v1/responses", handle_responses_ws)
    app.router.add_post("/v1/responses", handle_responses_post)
    app.router.add_post("/v1/messages", handle_messages_post)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/health", handle_health)

    return app


def main():
    parser = argparse.ArgumentParser(description="Codex Responses→Chat Completions Proxy")
    parser.add_argument("--port", type=int, default=15800, help="Listen port (default: 15800)")
    parser.add_argument("--host", default="127.0.0.1", help="Listen address (default: 127.0.0.1)")
    parser.add_argument(
        "--upstream",
        default="http://100.111.132.47:15910/v1",
        help="Upstream Chat Completions API base URL",
    )
    parser.add_argument("--api-key", default="", help="Default API key for upstream")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    log.info(f"Starting Codex proxy on {args.host}:{args.port}")
    log.info(f"Upstream: {args.upstream}")

    app = create_app(args.upstream, args.api_key)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
