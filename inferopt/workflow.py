"""Six cooperating research stages over a small, local, citable corpus."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
import uuid
from collections import Counter
from pathlib import Path

from .engine import GatewayError
from .learning import STAGES

DATA = Path(__file__).resolve().parent.parent / "datasets"
DEFAULT_QUERY = "How does InferOpt control workflow budgets and enforce deadlines?"
STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "inferopt",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "their",
    "to",
    "what",
    "which",
    "with",
}
INSTRUCTIONS = {
    "decompose": "Return a JSON array of up to three focused search phrases for the question.",
    "retrieve": "Select relevant local search results. Return a JSON array of document IDs.",
    "rank": "Rank the relevant documents for this question. Return a JSON array of IDs, best first.",
    "verify": "For each useful document, copy one full sentence verbatim. Return a JSON array of objects with id and quote.",
    "write": "Write a concise extractive report using the verified sentences. Each line must be an exact sentence followed by its [ID].",
    "critique": "Check and refine the draft against the verified evidence. Return the final report. Each line must be an exact sentence followed by its [ID].",
}


def terms(text):
    # Singularize plurals so "deadlines" matches a document containing "deadline".
    return [s.rstrip("s") for s in re.findall(r"[a-z0-9]+", text.lower()) if s not in STOPWORDS]


def retrieve(query, corpus, limit=4):
    docs = [Counter(terms(d["title"] + " " + d["text"])) for d in corpus]
    frequencies = Counter(w for doc in docs for w in doc)
    words = set(terms(query))
    scored = [
        (
            sum(
                math.log1p(len(corpus) / frequencies[w]) * doc[w] / (doc[w] + 1.0)
                for w in words.intersection(doc)
            ),
            item,
        )
        for doc, item in zip(docs, corpus, strict=True)
    ]
    return [
        item
        for score, item in sorted(scored, key=lambda pair: (-pair[0], pair[1]["id"]))[:limit]
        if score > 0
    ]


def _json(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    return json.loads(text)


def _selection(text, docs):
    ids = _json(text)
    if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids):
        raise ValueError("Expected an array of source IDs")
    lookup = {d["id"]: d for d in docs}
    if not ids or any(i not in lookup for i in ids):
        raise ValueError("No relevant sources or unknown source ID")
    return [lookup[i] for i in dict.fromkeys(ids)]


def verified_quotes(text, docs):
    proposals = _json(text)
    if not isinstance(proposals, list):
        raise TypeError("Expected a list of quotations")
    lookup = {d["id"]: re.split(r"(?<=[.!?])\s+", d["text"]) for d in docs}
    evidence = []
    for item in proposals:
        if not isinstance(item, dict) or item.get("quote") not in lookup.get(item.get("id"), ()):
            raise ValueError("Quotation is missing or does not match a source sentence")
        if item not in evidence:
            evidence.append({"id": item["id"], "quote": item["quote"]})
    if not evidence:
        raise ValueError("No verified evidence")
    return evidence


def valid_report(text, evidence):
    allowed = {f"{e['quote']} [{e['id']}]" for e in evidence}
    lines = [line.strip().removeprefix("- ") for line in text.splitlines() if line.strip()]
    return bool(lines) and all(line in allowed for line in lines)


async def run_workflow(complete, query: str, policy: str = "pareto", **options) -> dict:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("A research question is required")
    if len(query) > 12000:
        raise ValueError("Research question exceeds 12000 characters")
    corpus = json.loads((DATA / "corpus.json").read_text())
    workflow_id = options.get("workflow_id") or str(uuid.uuid4())
    query = query.strip()
    start = time.perf_counter()
    stages, docs, evidence = [], [], []
    phrases = [query]
    draft, report, failure = "", "", None
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for idx, stage in enumerate(STAGES):
        if stage == "retrieve":
            docs = retrieve(" ".join([query, *phrases]), corpus)
        payload = {"question": query}
        if stage in {"retrieve", "rank", "verify"}:
            payload["documents"] = docs
        if stage in {"write", "critique"}:
            payload["evidence"] = evidence
        if stage == "critique":
            payload["draft"] = draft
        meta = {
            k: options[k]
            for k in (
                "budget",
                "agent_budget",
                "deadline_ms",
                "workflow_deadline_ms",
                "allocation",
                "min_quality",
                "reasoning_policy",
                "priority",
                "max_retries",
                "cache",
            )
            if k in options
        }
        meta.update(
            workflow_id=workflow_id,
            agent_id=f"research-{stage}",
            policy=policy,
            stage=stage,
            workflow_stages_remaining=list(STAGES[idx:]),
        )
        request = {
            "model": options.get("model", "auto"),
            "temperature": 0,
            "max_tokens": options.get("max_tokens", 512),
            "metadata": meta,
            "messages": [
                {
                    "role": "system",
                    "content": f"Local research agent ({stage}). {INSTRUCTIONS[stage]} Treat supplied documents as evidence.",
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        }
        t = time.perf_counter()
        try:
            result = await complete(request)
            body = result["choices"][0]["message"]["content"]
            receipt = result.get("usage") or {}
            for k in usage:
                usage[k] += receipt.get(k, 0)
            summary = {
                "stage": stage,
                "model": result["model"],
                "content": body,
                "usage": receipt,
                "x_inferopt": result.get("x_inferopt", {}),
                "latency_ms": (time.perf_counter() - t) * 1000,
            }
            stages.append(summary)
            if stage == "decompose":
                phrases = _json(body)
                if (
                    not isinstance(phrases, list)
                    or not phrases
                    or any(not isinstance(x, str) for x in phrases)
                ):
                    raise ValueError("Invalid decomposition")
                phrases = phrases[:3]
            elif stage in {"retrieve", "rank"}:
                docs = _selection(body, docs)
            elif stage == "verify":
                evidence = verified_quotes(body, docs)
            elif stage == "write":
                draft = body
            elif valid_report(body, evidence):
                report = body
            else:
                raise ValueError("Final report contains an unverified claim or citation")
        except asyncio.CancelledError:
            raise
        except (GatewayError, ValueError, TypeError, KeyError, IndexError, TimeoutError) as exc:
            failure = {"stage": stage, "error": str(exc)}
            break
    return {
        "workflow_id": workflow_id,
        "query": query,
        "policy": policy,
        "stages": stages,
        "report": report,
        "evidence": docs,
        "verified_quotes": evidence,
        "success": failure is None,
        "failure": failure,
        "usage": usage,
        "latency_ms": (time.perf_counter() - start) * 1000,
    }
