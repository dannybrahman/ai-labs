"""Function -> tool definition conversion and simple dispatch (Ch 3, Listings 3.17-3.19).

This is the book's *final* version, which improves on the ch3 listing: it resolves type hints,
skips the injected `context` parameter, and handles list[...] and Pydantic types.
Still a known gap: Optional/union hints like `str | None` fall through to "string".
"""

import inspect
import json
from typing import get_type_hints


def function_to_input_schema(func) -> dict:
    """Convert a function's signature to a JSON Schema for tool parameters."""
    try:
        hints = get_type_hints(func)
    except Exception:
        # Fallback for closures where get_type_hints can't resolve annotations
        hints = {
            name: param.annotation
            for name, param in inspect.signature(func).parameters.items()
            if param.annotation is not inspect.Parameter.empty
        }
    sig = inspect.signature(func)

    properties = {}
    required = []

    for name, param in sig.parameters.items():
        if name in ("self", "context"):  # injected by the framework, never chosen by the LLM
            continue

        prop = {}
        hint = hints.get(name)

        if hint == str:
            prop["type"] = "string"
        elif hint == int:
            prop["type"] = "integer"
        elif hint == float:
            prop["type"] = "number"
        elif hint == bool:
            prop["type"] = "boolean"
        elif hint == list or (hasattr(hint, "__origin__") and hint.__origin__ is list):
            prop["type"] = "array"
            if hasattr(hint, "__args__") and hint.__args__:
                item_type = hint.__args__[0]
                if item_type == str:
                    prop["items"] = {"type": "string"}
                elif item_type == int:
                    prop["items"] = {"type": "integer"}
                elif hasattr(item_type, "model_json_schema"):
                    prop["items"] = item_type.model_json_schema()
        elif hasattr(hint, "model_json_schema"):
            prop = hint.model_json_schema()  # Pydantic model
        else:
            prop["type"] = "string"

        prop["description"] = f"Parameter: {name}"
        properties[name] = prop

        if param.default is inspect.Parameter.empty:
            required.append(name)

    schema = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def format_tool_definition(name: str, description: str, parameters: dict) -> dict:
    """Wrap a JSON Schema in the OpenAI function-calling envelope (LiteLLM converts for other providers)."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def function_to_tool_definition(func) -> dict:
    """Name + docstring + signature -> tool definition."""
    name = func.__name__
    description = inspect.getdoc(func) or f"Function: {name}"
    return format_tool_definition(name, description, function_to_input_schema(func))


def tool_execution(tool_box: dict, tool_call) -> str:
    """Execute a raw API tool call. Errors come back as strings so the LLM can read and recover."""
    func_name = tool_call.function.name
    if func_name not in tool_box:
        return f"Error: Unknown tool '{func_name}'"
    try:
        args = json.loads(tool_call.function.arguments)
        return str(tool_box[func_name](**args))
    except Exception as e:
        return f"Error executing {func_name}: {str(e)}"
