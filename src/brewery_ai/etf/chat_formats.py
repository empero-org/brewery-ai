"""Parsers for chat formats the column-based converter cannot read directly.

Two real-world layouts need structural parsing before they become ETF ``messages``:

* **ChatGPT / OpenAI conversation exports** (``conversations.json``): each conversation
  holds a ``mapping`` tree of nodes (``parent``/``children``/``message``), not a flat list.
  :func:`flatten_chatgpt` walks the active branch into ``[{role, content}, ...]``.
* **Role-tagged conversation logs** (``User: ...`` / ``Assistant: ...`` text):
  :func:`parse_role_log` splits them into messages.

Kept dependency-free so they are trivially unit-testable.
"""

from __future__ import annotations

import re
from typing import Any

# A line that starts with a speaker tag, e.g. "User:", "assistant:", "BOT:"
ROLE_LOG_RE = re.compile(r"(?im)^\s*(user|assistant|human|bot|gpt|model|me|them|system)\s*:")
_ROLE_SPLIT = re.compile(r"(?im)^\s*(user|assistant|human|bot|gpt|model|me|them|system)\s*:\s*")
_ROLE_MAP = {
    "user": "user", "human": "user", "me": "user",
    "assistant": "assistant", "bot": "assistant", "gpt": "assistant", "model": "assistant", "them": "assistant",
    "system": "system",
}


def _chatgpt_content(content: Any) -> str | None:
    """The text of a ChatGPT export content block, or None for non-text (tool / instruction)."""
    if isinstance(content, dict):
        if content.get("content_type") not in (None, "text"):
            return None
        parts = content.get("parts")
        return "".join(str(p) for p in parts) if isinstance(parts, list) else None
    return content if isinstance(content, str) else None


def is_chatgpt_mapping(value: Any) -> bool:
    """Does ``value`` look like a ChatGPT export ``mapping`` tree (node id -> node with message/children)?"""
    if not isinstance(value, dict) or not value:
        return False
    return any(isinstance(n, dict) and ("message" in n or "children" in n or "parent" in n) for n in value.values())


def flatten_chatgpt(mapping: Any) -> list[dict[str, Any]]:
    """Walk a ChatGPT export ``mapping`` tree into a flat ``[{role, content}, ...]`` message list.

    Follows each root's active branch (a node's first child) so regenerated replies collapse
    to the one the export shows. Non-text content (tools, instructions) and empty turns are skipped.
    """
    if not is_chatgpt_mapping(mapping):
        return []
    roots = [nid for nid, n in mapping.items() if isinstance(n, dict) and (n.get("parent") is None or n.get("parent") not in mapping)]
    messages: list[dict[str, Any]] = []
    for root in roots:
        cur, seen = root, set()
        while cur in mapping and cur not in seen:
            seen.add(cur)
            node = mapping[cur]
            msg = node.get("message") if isinstance(node, dict) else None
            if isinstance(msg, dict):
                author = msg.get("author")
                role = author.get("role") if isinstance(author, dict) else author
                content = _chatgpt_content(msg.get("content"))
                if role and content:
                    messages.append({"role": str(role), "content": content})
            children = (node.get("children") or []) if isinstance(node, dict) else []
            cur = children[0] if children else None
    return messages


def looks_like_role_log(text: Any) -> bool:
    """True when ``text`` carries at least two role-tagged lines (a conversation, not prose)."""
    return isinstance(text, str) and len(ROLE_LOG_RE.findall(text)) >= 2


def parse_role_log(text: Any) -> list[dict[str, Any]]:
    """Parse a role-tagged conversation log (``User: ...`` / ``Assistant: ...``) into messages."""
    parts = _ROLE_SPLIT.split("\n" + str(text or ""))
    messages: list[dict[str, Any]] = []
    for i in range(1, len(parts) - 1, 2):
        role = _ROLE_MAP.get(parts[i].lower(), "user")
        content = parts[i + 1].strip()
        if content:
            messages.append({"role": role, "content": content})
    return messages