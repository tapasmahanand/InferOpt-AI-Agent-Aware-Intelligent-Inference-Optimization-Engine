"""Async LangGraph node for a MessagesState graph using the OpenAI wire API."""

from __future__ import annotations

from uuid import uuid4

import httpx


def inference_node(
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str | None = None,
    model: str = "inferopt/auto",
    **metadata,
):
    from langchain_core.messages import AIMessage, convert_to_openai_messages

    async def node(state, config):
        thread = (config or {}).get("configurable", {}).get("thread_id")
        meta = {**metadata, "workflow_id": str(thread or state.get("workflow_id") or uuid4().hex)}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        request = {
            "model": model,
            "messages": convert_to_openai_messages(state["messages"]),
            "metadata": meta,
        }
        async with httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers=headers,
            timeout=meta.get("deadline_ms", 60000) / 1000 + 5,
        ) as client:
            response = await client.post("chat/completions", json=request)
            response.raise_for_status()
        data = response.json()
        return {
            "messages": [
                AIMessage(
                    content=data["choices"][0]["message"]["content"] or "",
                    response_metadata={"model": data["model"], "trace_id": data["x_inferopt"]["id"]},
                )
            ]
        }

    return node
