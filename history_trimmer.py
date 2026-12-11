import copy
from typing import Any, Dict, List, Tuple


DEFAULT_TRIMMER_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "keep_recent_turns": 2,
    "protected_tool_chars": 12000,
    "soft_trim_min_chars": 2200,
    "soft_trim_head_chars": 900,
    "soft_trim_tail_chars": 900,
    "hard_clear_total_chars_threshold": 56000,  # ~14k estimated tokens
}


def estimate_chars(messages: List[Dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    total += len(str(part.get("text", "")))
                elif isinstance(part, str):
                    total += len(part)
        elif content is not None:
            total += len(str(content))

        if msg.get("tool_calls"):
            total += len(str(msg["tool_calls"]))
    return total


def _extract_text_and_mode(content: Any) -> Tuple[str, str]:
    """Return (text, mode) where mode is 'str' or 'list_text'."""
    if isinstance(content, str):
        return content, "str"
    if isinstance(content, list):
        texts: List[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                texts.append(str(part.get("text", "")))
            elif isinstance(part, str):
                texts.append(part)
        return "\n".join(texts), "list_text"
    return str(content or ""), "str"


def _set_text_preserve_mode(msg: Dict[str, Any], new_text: str, mode: str) -> None:
    if mode == "list_text" and isinstance(msg.get("content"), list):
        replaced = False
        new_list: List[Any] = []
        for part in msg["content"]:
            if isinstance(part, dict) and part.get("type") == "text" and not replaced:
                updated = dict(part)
                updated["text"] = new_text
                new_list.append(updated)
                replaced = True
            elif not (isinstance(part, dict) and part.get("type") == "text"):
                new_list.append(part)
        if not replaced:
            new_list.insert(0, {"type": "text", "text": new_text})
        msg["content"] = new_list
    else:
        msg["content"] = new_text


def _find_protected_tool_indices(messages: List[Dict[str, Any]], keep_recent_turns: int, protected_tool_chars: int) -> set[int]:
    """Protect tool messages in recent turns plus a rolling char budget from the end."""
    protected: set[int] = set()
    user_turns_seen = 0
    budget_left = max(0, protected_tool_chars)

    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        role = msg.get("role")
        if role == "user":
            user_turns_seen += 1
        if role == "tool":
            txt, _ = _extract_text_and_mode(msg.get("content"))
            in_recent_turn = user_turns_seen <= max(0, keep_recent_turns)
            in_budget = len(txt) <= budget_left
            if in_recent_turn or in_budget:
                protected.add(idx)
                budget_left = max(0, budget_left - len(txt))
    return protected


def trim_messages(messages: List[Dict[str, Any]], trimmer_cfg: Dict[str, Any] | None = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Two-pass history trimmer for role='tool' outputs:
    - Pass 1 (Soft Trim): Keep head + tail for moderately large old tool outputs.
    - Pass 2 (Hard Clear): Replace oldest non-protected tool outputs if total payload still exceeds threshold.
    """
    cfg = {**DEFAULT_TRIMMER_CONFIG, **(trimmer_cfg or {})}
    before_chars = estimate_chars(messages)

    stats: Dict[str, Any] = {
        "enabled": bool(cfg.get("enabled", True)),
        "before_chars": before_chars,
        "after_chars": before_chars,
        "saved_chars": 0,
        "est_tokens_saved": 0,
        "soft_trimmed_count": 0,
        "hard_cleared_count": 0,
    }

    if not cfg.get("enabled", True) or not messages:
        return messages, stats

    out = copy.deepcopy(messages)
    keep_recent_turns = int(cfg.get("keep_recent_turns", 2))
    protected_tool_chars = int(cfg.get("protected_tool_chars", 12000))
    soft_min = int(cfg.get("soft_trim_min_chars", 2200))
    head_chars = int(cfg.get("soft_trim_head_chars", 900))
    tail_chars = int(cfg.get("soft_trim_tail_chars", 900))
    hard_threshold = int(cfg.get("hard_clear_total_chars_threshold", 56000))

    protected_indices = _find_protected_tool_indices(out, keep_recent_turns, protected_tool_chars)

    # Pass 1: Soft trim (head + tail)
    for idx, msg in enumerate(out):
        if msg.get("role") != "tool" or idx in protected_indices:
            continue
        raw_text, mode = _extract_text_and_mode(msg.get("content"))
        if len(raw_text) > soft_min and len(raw_text) > (head_chars + tail_chars + 120):
            head = raw_text[:head_chars] if head_chars > 0 else ""
            tail = raw_text[-tail_chars:] if tail_chars > 0 else ""
            omitted = len(raw_text) - len(head) - len(tail)
            trimmed_text = (
                f"{head}\n\n"
                f"[...Trimmer: {omitted} chars dipotong dari bagian tengah tool output lama...]\n\n"
                f"{tail}"
            )
            _set_text_preserve_mode(msg, trimmed_text, mode)
            stats["soft_trimmed_count"] += 1

    # Pass 2: Hard clear oldest non-protected tool outputs if total chars still above threshold
    if estimate_chars(out) > hard_threshold:
        for idx, msg in enumerate(out):
            if estimate_chars(out) <= hard_threshold:
                break
            if msg.get("role") != "tool" or idx in protected_indices:
                continue
            raw_text, mode = _extract_text_and_mode(msg.get("content"))
            if len(raw_text) > 180:
                placeholder = f"[Tool output lama dipangkas ({len(raw_text)} chars) untuk menghemat konteks/TPM]"
                _set_text_preserve_mode(msg, placeholder, mode)
                stats["hard_cleared_count"] += 1

    after_chars = estimate_chars(out)
    saved = max(0, before_chars - after_chars)
    stats["after_chars"] = after_chars
    stats["saved_chars"] = saved
    stats["est_tokens_saved"] = round(saved / 4)
    return out, stats