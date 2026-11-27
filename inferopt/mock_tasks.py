"""Deterministic, limited text solvers for the local provider. No answer-key access."""

import json
import re


def _research(stage, payload):
    if stage == "decompose":
        return json.dumps(
            [word.strip(" ?") for word in re.split(r"\s+and\s+", payload["question"])][:3]
        )
    docs = payload.get("documents", [])
    if stage in {"retrieve", "rank"}:
        return json.dumps([d["id"] for d in docs[:3]])
    if stage == "verify":
        return json.dumps(
            [{"id": d["id"], "quote": re.split(r"(?<=[.!?])\s+", d["text"])[0]} for d in docs]
        )
    if stage in {"write", "critique"}:
        return "\n".join(f"{e['quote']} [{e['id']}]" for e in payload.get("evidence", []))
    return None


def respond(request: dict, tier: str) -> str | None:
    msgs = request.get("messages", [])
    sys_msg = next((m.get("content", "") for m in msgs if m.get("role") == "system"), "")
    prompt = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
    if not isinstance(prompt, str) or not isinstance(sys_msg, str):
        return None
    if not sys_msg:
        instruction = prompt.removeprefix("Please ").partition("\n")
        if instruction[1] and instruction[0].startswith("Classify"):
            sys_msg, prompt = instruction[0], instruction[2]
    stage = re.match(r"Local research agent \((\w+)\)", sys_msg)
    if stage:
        try:
            return _research(stage[1], json.loads(prompt))
        except (ValueError, TypeError, KeyError):
            return None
    if sys_msg.startswith("Classify"):
        lowered = prompt.lower()
        mapping = {
            "billing": ("invoice", "charged", "refund"),
            "access": ("login", "password", "sign in"),
            "delivery": ("shipment", "parcel", "package"),
        }
        return next(
            (label for label, words in mapping.items() if any(w in lowered for w in words)), "unknown"
        )
    if sys_msg.startswith("Extract"):
        pairs = re.findall(r"([a-z_]+)\s*=\s*([\w.-]+)", prompt)
        if tier != "small":
            pairs += re.findall(r"([a-z_]+)\s*:\s*([\w.-]+)", prompt)
        return json.dumps(dict(pairs))
    if sys_msg.startswith("Calculate"):
        numbers = [int(x) for x in re.findall(r"\b\d+\b", prompt)]
        if len(numbers) != 2:
            return "unknown"
        a, b = numbers
        if "each" in prompt or "*" in prompt:
            return str(a * b)
        if "remain" in prompt or "-" in prompt:
            return str(a - b)
        return str(a + b)
    if sys_msg.startswith("Summarize"):
        sentences = re.split(r"(?<=[.!?])\s+", prompt)
        return " ".join(sentences[: 1 if tier == "small" else 2])
    if sys_msg.startswith("Answer the relationship"):
        edges = re.findall(r"(\w+) -> (\w+)", prompt)
        node = prompt.rsplit("from ", 1)[-1].strip(" ?.")
        graph = dict(edges)
        for _ in range(1 if tier == "small" else 2):
            node = graph.get(node, node)
        return node
    if sys_msg.startswith("Answer from the passage"):
        passage = prompt.split("\nQuestion:", 1)[0].removeprefix("Passage: ")
        return re.split(r"(?<=[.!?])\s+", passage)[0]
    if sys_msg.startswith("Trace this Python"):
        # Interpret two small syntax patterns. Never execute generated or supplied code.
        items = re.search(r"\[(\d+(?:,\s*\d+)*)\]", prompt)
        if not items:
            return "unknown"
        numbers = [int(x) for x in items[1].split(",")]
        if "len(" in prompt:
            return str(len(numbers))
        if "sum(" in prompt:
            return str(sum(numbers))
        if tier != "small" and "max(" in prompt:
            return str(max(numbers))
        return "unknown"
    return None
