"""Validated gateway input and deterministic completion checks."""

from __future__ import annotations

import json
import math
import re
from typing import Annotated, Literal

from jsonschema import Draft202012Validator, SchemaError
from pydantic import BaseModel, ConfigDict, Field, model_validator
from referencing import Registry

Id = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_.:/-]+$")]
Tokens = Annotated[int, Field(ge=0, le=100000000)]
Limit = Annotated[int, Field(ge=1, le=131072)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Budget(Strict):
    input_tokens: Tokens | None = None
    output_tokens: Tokens | None = None
    usd: float | None = Field(default=None, ge=0, le=1000)
    tool_calls: int | None = Field(default=None, ge=0, le=10000)


class Metadata(Strict):
    workflow_id: Id | None = None
    agent_id: Id | None = None
    stage: Id = "request"
    policy: Literal["pareto", "cheapest", "strongest", "weighted", "static"] = "pareto"
    allocation: Literal["utility", "static", "dynamic", "equal"] = "utility"
    reasoning_policy: Literal["low", "medium", "high", "adaptive"] = "adaptive"
    min_quality: float = Field(default=0, ge=0, le=1)
    deadline_ms: int = Field(default=60000, ge=1, le=300000)
    workflow_deadline_ms: int | None = Field(default=None, ge=1, le=86400000)
    workflow_stages_remaining: (
        Annotated[int, Field(ge=1, le=100)] | Annotated[list[Id], Field(max_length=100)]
    ) = 1
    budget: Budget | None = None
    agent_budget: Budget | None = None
    priority: int = Field(default=5, ge=0, le=9)
    max_retries: int = Field(default=2, ge=0, le=2)
    cache: bool = True
    cache_safe: bool = False
    context_version: Id = "1"
    task_category: Id | None = None


class CallFunction(Strict):
    name: Id
    arguments: str = Field(max_length=65536)


class ToolCall(Strict):
    id: Id
    type: Literal["function"] = "function"
    function: CallFunction


class Message(Strict):
    role: Literal["user", "system", "developer", "assistant", "tool"]
    content: str | None = Field(default=None, max_length=131072)
    name: Id | None = None
    tool_call_id: Id | None = None
    tool_calls: Annotated[list[ToolCall], Field(max_length=32)] | None = None

    @model_validator(mode="after")
    def validate_message(self):
        if self.content is None and not (self.role == "assistant" and self.tool_calls):
            raise ValueError("A message needs content or assistant tool calls")
        if (self.role == "tool") != (self.tool_call_id is not None):
            raise ValueError("Tool messages require a tool_call_id")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("Only assistant messages may contain tool calls")
        return self


def check_schema(schema):
    if not isinstance(schema, dict) or len(json.dumps(schema)) > 20000:
        raise ValueError("Invalid JSON schema")

    def inspect(node):
        if isinstance(node, dict):
            for k, value in node.items():
                if k in {"$ref", "$dynamicRef", "$recursiveRef"} and (
                    not isinstance(value, str) or not value.startswith("#")
                ):
                    raise ValueError("Only local schema references are supported")
                inspect(value)
        elif isinstance(node, list):
            for item in node:
                inspect(item)

    inspect(schema)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError("Invalid JSON schema") from exc
    return schema


class Completion(Strict):
    model: str = Field(default="inferopt/auto", min_length=1, max_length=200)
    messages: list[Message] = Field(min_length=1, max_length=128)
    max_tokens: Limit | None = None
    max_completion_tokens: Limit | None = None
    stream: bool = False
    stream_options: dict[str, bool] | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    seed: int | None = None
    stop: Annotated[str, Field(max_length=128)] | Annotated[list[str], Field(max_length=4)] | None = (
        None
    )
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    user: str | None = Field(default=None, max_length=128)
    tools: Annotated[list[dict], Field(min_length=1, max_length=32)] | None = None
    tool_choice: str | dict | None = None
    parallel_tool_calls: Literal[False] | None = None
    response_format: dict | None = None
    reasoning: dict | None = None
    metadata: Metadata = Field(default_factory=Metadata)

    @model_validator(mode="after")
    def options(self):
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ValueError("Supply one completion token ceiling")
        if self.stream_options and set(self.stream_options) - {"include_usage"}:
            raise ValueError("Unsupported stream option")
        if self.response_format is not None:
            kind = self.response_format.get("type")
            if kind not in {"text", "json_object", "json_schema"}:
                raise ValueError("Unsupported response format")
            if kind == "json_schema":
                fmt = self.response_format.get("json_schema")
                if not isinstance(fmt, dict) or not fmt.get("name"):
                    raise ValueError("A named JSON schema is required")
                check_schema(fmt.get("schema"))
        for tool in self.tools or []:
            f = tool.get("function")
            if (
                tool.get("type") != "function"
                or not isinstance(f, dict)
                or not isinstance(f.get("name"), str)
            ):
                raise ValueError("Invalid function tool")
            check_schema(f.get("parameters", {"type": "object"}))
        if self.tool_choice is not None and not self.tools:
            raise ValueError("tool_choice requires tools")
        if isinstance(self.tool_choice, dict):
            f = self.tool_choice.get("function")
            if (
                self.tool_choice.get("type") != "function"
                or not isinstance(f, dict)
                or f.get("name") not in [t["function"]["name"] for t in self.tools or []]
            ):
                raise ValueError("Unknown chosen tool")
        if isinstance(self.tool_choice, str) and self.tool_choice not in {"auto", "none", "required"}:
            raise ValueError("Unsupported tool choice")
        if self.reasoning is not None:
            if set(self.reasoning) == {"effort"} and self.reasoning["effort"] in (
                "low",
                "medium",
                "high",
            ):
                pass
            elif not (
                set(self.reasoning) == {"max_tokens"}
                and type(self.reasoning["max_tokens"]) is int
                and 0 < self.reasoning["max_tokens"] <= 131072
            ):
                raise ValueError(
                    "Supply a supported reasoning effort or a positive reasoning token limit"
                )
        return self


class InvalidOutput(ValueError):
    pass


def valid_text(chunk: str) -> bool:
    return isinstance(chunk, str) and re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", chunk) is None


def parse_json(text):
    def finite(value):
        if not math.isfinite(float(value)):
            raise ValueError("Non-finite JSON number")

    try:
        return json.loads(text, parse_constant=finite)
    except (ValueError, TypeError, RecursionError) as exc:
        raise InvalidOutput("Invalid JSON output") from exc


def conforms(value, schema):
    try:
        valid = Draft202012Validator(schema, registry=Registry()).is_valid(value)
    except Exception as exc:
        raise InvalidOutput("Could not validate the schema") from exc
    if not valid:
        raise InvalidOutput("Output failed schema validation")


def validate_output(req, text, calls, finish):
    if finish not in {"stop", "length", "tool_calls"} or not valid_text(text):
        raise InvalidOutput("Provider did not return usable output")
    choice = req.get("tool_choice")
    if calls:
        if len(calls) != 1 or choice == "none" or finish != "tool_calls":
            raise InvalidOutput("Unexpected tool calls")
        available = {item["function"]["name"]: item["function"] for item in req.get("tools", [])}
        for call in calls:
            name = call["function"]["name"]
            if (
                not call["id"]
                or name not in available
                or (isinstance(choice, dict) and choice["function"]["name"] != name)
            ):
                raise InvalidOutput("Unknown tool call")
            conforms(parse_json(call["function"]["arguments"]), available[name].get("parameters", {}))
        return
    if not text.strip() or finish == "tool_calls" or choice == "required" or isinstance(choice, dict):
        raise InvalidOutput("Missing required output")
    fmt = req.get("response_format", {})
    if fmt.get("type", "text") != "text":
        value = parse_json(text)
        if fmt["type"] == "json_object" and not isinstance(value, dict):
            raise InvalidOutput("Expected a JSON object")
        if fmt["type"] == "json_schema":
            conforms(value, fmt["json_schema"]["schema"])
