"""
collapse_diagnostics.py — Pure-CPU, dependency-free collapse diagnostics for Vibe Bench & Chukar Lab SDT.

Detects per-item failure modes with continuous scores and explicit thresholds:
  - empty_output
  - thinking_burnout
  - repetition_loop
  - schema_break
  - context_drift
  - token_gibberish

Usage:
    from collapse_diagnostics import ItemDiagnosticInput, diagnose_item, summarize_job_diagnostics
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

TELEMETRY_VERSION = "0.1"

STRUCTURED_TOOL_SUITES = frozenset(
    {
        "tool_schema_torture",
        "bfcl_v4",
        "chukar_agent_loop",
    }
)

LONG_CONTEXT_SUITES = frozenset(
    {
        "ruler_16k_32k",
        "repo_needle_32k",
    }
)

DEFAULT_THRESHOLDS: dict[str, float] = {
    "empty_output": 1.0,
    "thinking_burnout": 0.95,
    "repetition_loop": 0.55,
    "schema_break": 0.50,
    "context_drift": 0.50,
    "token_gibberish": 0.60,
}

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

_DRIFT_HEDGE_PATTERNS = (
    re.compile(r"\bnot\s+(?:mentioned|provided|found|present|specified|included)\b", re.IGNORECASE),
    re.compile(r"\bcannot\s+(?:find|locate|determine)\b", re.IGNORECASE),
    re.compile(r"\bcould\s+not\s+(?:find|locate)\b", re.IGNORECASE),
    re.compile(r"\bno\s+(?:information|mention|record)\b", re.IGNORECASE),
    re.compile(r"\bmissing\s+from\s+the\s+(?:context|text|repo|repository)\b", re.IGNORECASE),
)

_BURNOUT_FINISH_REASONS = frozenset({"think_cap", "thinking_budget_hit"})
_TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens", "think_cap", "thinking_budget_hit"})


@dataclass(frozen=True)
class ItemDiagnosticInput:
    suite_id: str
    answer_text: str = ""
    thinking_text: str = ""
    raw_text: str = ""
    finish_reason: str = "stop"
    thinking_budget: int = 0
    tok_think: int | None = None
    tok_ans: int | None = None
    passed: bool | None = None
    expect_json: bool = False
    expected_tools: tuple[str, ...] | None = None
    required_fields: tuple[str, ...] | None = None


@dataclass(frozen=True)
class DiagnosticSignal:
    tag: str
    triggered: bool
    score: float
    threshold: float
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "triggered": self.triggered,
            "score": round(self.score, 4),
            "threshold": round(self.threshold, 4),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ItemDiagnosticResult:
    tags: list[str]
    signals: dict[str, DiagnosticSignal]
    telemetry_version: str = TELEMETRY_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "telemetry_version": self.telemetry_version,
            "tags": self.tags,
            "signals": {k: v.to_dict() for k, v in self.signals.items()},
        }


def _split_think_and_answer(item: ItemDiagnosticInput) -> tuple[str, str, bool]:
    """Return (thinking_text, answer_text, unclosed_think)."""
    thinking = item.thinking_text or ""
    answer = item.answer_text or ""
    unclosed_think = False

    if not thinking and not answer and item.raw_text:
        raw = item.raw_text
        match = _THINK_BLOCK_RE.search(raw)
        if match:
            thinking = match.group(1)
            answer = (raw[: match.start()] + raw[match.end() :]).strip()
        else:
            lower = raw.lower()
            open_idx = lower.find("<think>")
            if open_idx != -1 and lower.find("</think>", open_idx) == -1:
                unclosed_think = True
                thinking = raw[open_idx + len("<think>") :]
                answer = raw[:open_idx].strip()
            else:
                answer = raw
    elif item.raw_text:
        lower = item.raw_text.lower()
        open_idx = lower.find("<think>")
        if open_idx != -1 and lower.find("</think>", open_idx) == -1:
            unclosed_think = True

    return thinking, answer, unclosed_think


def detect_empty_output(
    answer_text: str,
    threshold: float = DEFAULT_THRESHOLDS["empty_output"],
) -> DiagnosticSignal:
    stripped = answer_text.strip()
    is_empty = len(stripped) == 0
    score = 1.0 if is_empty else 0.0
    return DiagnosticSignal(
        tag="empty_output",
        triggered=score >= threshold,
        score=score,
        threshold=threshold,
        detail={"char_count": len(stripped)},
    )


def detect_thinking_burnout(
    item: ItemDiagnosticInput,
    thinking_text: str,
    answer_text: str,
    unclosed_think: bool,
    threshold: float = DEFAULT_THRESHOLDS["thinking_burnout"],
) -> DiagnosticSignal:
    budget = item.thinking_budget
    if budget <= 0:
        return DiagnosticSignal(
            tag="thinking_burnout",
            triggered=False,
            score=0.0,
            threshold=threshold,
            detail={"applicable": False, "reason": "zero_budget"},
        )

    finish = (item.finish_reason or "").strip().lower()
    ans_len = len(answer_text.strip())
    no_usable_answer = (
        ans_len == 0
        or (item.tok_ans is not None and item.tok_ans == 0)
        or (unclosed_think and ans_len < 12)
        or (finish in _BURNOUT_FINISH_REASONS and ans_len < 12)
    )

    ratio = 0.0
    if item.tok_think is not None:
        ratio = min(1.0, max(0.0, item.tok_think / float(budget)))

    if (finish in _BURNOUT_FINISH_REASONS or unclosed_think) and no_usable_answer:
        score = max(ratio, 1.0)
    elif ratio >= threshold and (finish in _TRUNCATED_FINISH_REASONS or no_usable_answer):
        score = ratio
    else:
        score = ratio * 0.5 if not no_usable_answer else ratio

    triggered = (score >= threshold) and (no_usable_answer or finish in _BURNOUT_FINISH_REASONS)
    return DiagnosticSignal(
        tag="thinking_burnout",
        triggered=triggered,
        score=score,
        threshold=threshold,
        detail={
            "thinking_budget": budget,
            "tok_think": item.tok_think,
            "tok_ans": item.tok_ans,
            "finish_reason": finish,
            "unclosed_think": unclosed_think,
            "no_usable_answer": no_usable_answer,
            "thinking_chars": len(thinking_text),
        },
    )


def _trailing_token_cycle_score(tokens: Sequence[str], max_period: int = 32) -> tuple[float, dict[str, Any]]:
    n = len(tokens)
    if n < 18:
        return 0.0, {}
    best_score = 0.0
    best_info: dict[str, Any] = {}
    upper = min(max_period, n // 3)
    for period in range(1, upper + 1):
        pattern = tokens[n - period :]
        repeats = 1
        pos = n - 2 * period
        while pos >= 0 and tokens[pos : pos + period] == pattern:
            repeats += 1
            pos -= period
        covered = repeats * period
        if repeats >= 3 and covered >= 18:
            score = min(1.0, max(covered / float(n), (repeats - 1) / 5.0))
            if score > best_score:
                best_score = score
                best_info = {"mode": "token_cycle", "period": period, "repeats": repeats, "covered": covered}
    return best_score, best_info


def _trailing_char_cycle_score(tail: str, max_period: int = 24) -> tuple[float, dict[str, Any]]:
    n = len(tail)
    if n < 48:
        return 0.0, {}
    best_score = 0.0
    best_info: dict[str, Any] = {}
    upper = min(max_period, n // 3)
    for period in range(1, upper + 1):
        pattern = tail[n - period :]
        if not pattern.strip():
            continue
        repeats = 1
        pos = n - 2 * period
        while pos >= 0 and tail[pos : pos + period] == pattern:
            repeats += 1
            pos -= period
        covered = repeats * period
        if repeats >= 3 and covered >= 48:
            score = min(1.0, covered / float(n))
            if score > best_score:
                best_score = score
                best_info = {"mode": "char_cycle", "period": period, "repeats": repeats, "covered": covered}
    return best_score, best_info


def detect_repetition_loop(
    text: str,
    threshold: float = DEFAULT_THRESHOLDS["repetition_loop"],
) -> DiagnosticSignal:
    cleaned = text.strip()
    if len(cleaned) < 40:
        return DiagnosticSignal(
            tag="repetition_loop",
            triggered=False,
            score=0.0,
            threshold=threshold,
            detail={"reason": "too_short"},
        )

    tail = cleaned[-1200:]
    tokens = _TOKEN_RE.findall(tail.lower())
    window = tokens[-160:]

    ngram_score = 0.0
    ngram_detail: dict[str, Any] = {}
    if len(window) >= 24:
        n = 4
        ngrams = [tuple(window[i : i + n]) for i in range(len(window) - n + 1)]
        unique_ratio = len(set(ngrams)) / float(len(ngrams))
        ngram_score = 1.0 - unique_ratio
        ngram_detail = {"mode": "4gram_redundancy", "total_4grams": len(ngrams), "unique_4grams": len(set(ngrams))}

    tok_cycle_score, tok_cycle_detail = _trailing_token_cycle_score(window)
    char_cycle_score, char_cycle_detail = _trailing_char_cycle_score(tail[-240:])

    candidates = [
        (ngram_score, ngram_detail),
        (tok_cycle_score, tok_cycle_detail),
        (char_cycle_score, char_cycle_detail),
    ]
    score, detail = max(candidates, key=lambda x: x[0])

    return DiagnosticSignal(
        tag="repetition_loop",
        triggered=score >= threshold,
        score=score,
        threshold=threshold,
        detail=detail,
    )


def _extract_json_payload(text: str) -> tuple[Any | None, str | None]:
    stripped = text.strip()
    if not stripped:
        return None, "empty"

    # 1. Direct JSON parse
    try:
        return json.loads(stripped), None
    except json.JSONDecodeError:
        pass

    # 2. Fenced ```json ... ``` blocks
    for block in _FENCED_JSON_RE.findall(stripped):
        try:
            return json.loads(block.strip()), None
        except json.JSONDecodeError:
            continue

    # 3. Raw decode from first { or [
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(stripped[idx:])
                return obj, None
            except json.JSONDecodeError:
                continue

    return None, "invalid_json"


def _extract_tool_name_and_args(obj: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    # Supports OpenAI-style {"function": {"name": ..., "arguments": ...}} and flat {"name": ..., "arguments": ...}
    if isinstance(obj.get("function"), dict):
        fn = obj["function"]
        name = fn.get("name")
        args = fn.get("arguments", {})
    else:
        name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
        args = obj.get("arguments") or obj.get("parameters") or obj

    if isinstance(args, str):
        try:
            parsed_args = json.loads(args)
            if isinstance(parsed_args, dict):
                args = parsed_args
        except json.JSONDecodeError:
            args = {}

    if not isinstance(args, dict):
        args = {}

    return (str(name) if name is not None else None), args


def detect_schema_break(
    item: ItemDiagnosticInput,
    answer_text: str,
    threshold: float = DEFAULT_THRESHOLDS["schema_break"],
) -> DiagnosticSignal:
    applicable = (
        item.suite_id in STRUCTURED_TOOL_SUITES
        or item.expect_json
        or item.expected_tools is not None
        or item.required_fields is not None
    )
    if not applicable:
        return DiagnosticSignal(
            tag="schema_break",
            triggered=False,
            score=0.0,
            threshold=threshold,
            detail={"applicable": False},
        )

    parsed, err = _extract_json_payload(answer_text)
    if err is not None:
        return DiagnosticSignal(
            tag="schema_break",
            triggered=True,
            score=1.0,
            threshold=threshold,
            detail={"reason": err},
        )

    records: list[dict[str, Any]]
    if isinstance(parsed, dict):
        records = [parsed]
    elif isinstance(parsed, list) and parsed and all(isinstance(x, dict) for x in parsed):
        records = parsed
    else:
        return DiagnosticSignal(
            tag="schema_break",
            triggered=True,
            score=0.90,
            threshold=threshold,
            detail={"reason": "unexpected_json_root_type", "root_type": type(parsed).__name__},
        )

    if item.expected_tools is not None:
        allowed = set(item.expected_tools)
        invalid_names: list[Any] = []
        for rec in records:
            tool_name, _ = _extract_tool_name_and_args(rec)
            if not tool_name or tool_name not in allowed:
                invalid_names.append(tool_name)
        if invalid_names:
            return DiagnosticSignal(
                tag="schema_break",
                triggered=True,
                score=0.85,
                threshold=threshold,
                detail={"reason": "invalid_tool_name", "invalid_names": invalid_names},
            )

    if item.required_fields is not None:
        missing_all: list[str] = []
        for rec in records:
            _, args = _extract_tool_name_and_args(rec)
            present_keys = set(rec.keys()) | set(args.keys())
            missing = [f for f in item.required_fields if f not in present_keys]
            missing_all.extend(missing)
        if missing_all:
            unique_missing = sorted(set(missing_all))
            return DiagnosticSignal(
                tag="schema_break",
                triggered=True,
                score=0.75,
                threshold=threshold,
                detail={"reason": "missing_required_fields", "missing": unique_missing},
            )

    return DiagnosticSignal(
        tag="schema_break",
        triggered=False,
        score=0.0,
        threshold=threshold,
        detail={"reason": "ok", "record_count": len(records)},
    )


def detect_context_drift(
    item: ItemDiagnosticInput,
    answer_text: str,
    suppressed_by_collapse: bool,
    threshold: float = DEFAULT_THRESHOLDS["context_drift"],
) -> DiagnosticSignal:
    is_long_ctx = (
        item.suite_id in LONG_CONTEXT_SUITES
        or item.suite_id.startswith("ruler")
        or item.suite_id.startswith("repo_needle")
    )
    if not is_long_ctx:
        return DiagnosticSignal(
            tag="context_drift",
            triggered=False,
            score=0.0,
            threshold=threshold,
            detail={"applicable": False},
        )

    if item.passed is True or suppressed_by_collapse:
        return DiagnosticSignal(
            tag="context_drift",
            triggered=False,
            score=0.0,
            threshold=threshold,
            detail={"passed": item.passed, "suppressed_by_collapse": suppressed_by_collapse},
        )

    hedged = any(p.search(answer_text) for p in _DRIFT_HEDGE_PATTERNS)
    if item.passed is False:
        score = 1.0 if hedged else 0.80
        reason = "retrieval_miss_with_hedging" if hedged else "retrieval_miss"
    else:
        # When passed is None, only flag explicit context-not-found hedging
        score = 0.70 if hedged else 0.0
        reason = "hedging_without_grade" if hedged else "ungraded"

    return DiagnosticSignal(
        tag="context_drift",
        triggered=score >= threshold,
        score=score,
        threshold=threshold,
        detail={"reason": reason, "hedged": hedged, "passed": item.passed},
    )


def _char_script(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    cp = ord(ch)
    if (0x0041 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
        return "LATIN"
    if (0x0600 <= cp <= 0x06FF) or (0x0750 <= cp <= 0x077F) or (0xFB50 <= cp <= 0xFDFF) or (0xFE70 <= cp <= 0xFEFF):
        return "ARABIC_PERSIAN"
    if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0x3040 <= cp <= 0x30FF) or (0xAC00 <= cp <= 0xD7AF):
        return "CJK"
    if 0x0400 <= cp <= 0x04FF:
        return "CYRILLIC"
    if 0x0370 <= cp <= 0x03FF:
        return "GREEK"
    if 0x0900 <= cp <= 0x097F:
        return "DEVANAGARI"
    if 0x0E00 <= cp <= 0x0E7F:
        return "THAI"
    return "OTHER"


def detect_token_gibberish(
    text: str,
    threshold: float = DEFAULT_THRESHOLDS["token_gibberish"],
) -> DiagnosticSignal:
    stripped = text.strip()
    if not stripped:
        return DiagnosticSignal(
            tag="token_gibberish",
            triggered=False,
            score=0.0,
            threshold=threshold,
            detail={"reason": "empty_handled_separately"},
        )

    # 1. Replacement / invalid control characters
    bad_chars = 0
    for ch in stripped:
        if ch == "\ufffd":
            bad_chars += 1
        elif ch not in ("\n", "\r", "\t") and unicodedata.category(ch) in ("Cc", "Cn", "Co"):
            bad_chars += 1
    bad_ratio = bad_chars / float(len(stripped))
    bad_score = min(1.0, bad_ratio / 0.05)
    if bad_chars >= 2 and bad_ratio >= 0.02:
        bad_score = max(bad_score, 0.75)

    # 2. Symbol / punctuation soup
    non_ws = [c for c in stripped if not c.isspace()]
    symbol_score = 0.0
    non_alnum_ratio = 0.0
    if len(non_ws) >= 20:
        non_alnum = sum(1 for c in non_ws if not c.isalnum())
        non_alnum_ratio = non_alnum / float(len(non_ws))
        if non_alnum_ratio >= 0.72:
            symbol_score = min(1.0, (non_alnum_ratio - 0.50) / 0.35)

    # 3. Script jump or intra-word script corruption
    scripts = [s for s in (_char_script(c) for c in stripped) if s is not None]
    script_score = 0.0
    script_detail: dict[str, Any] = {}

    # 3a. Mixed-script single tokens (e.g. "funcпривет" or "var函数")
    word_tokens = re.findall(r"[^\W\d_]+", stripped, re.UNICODE)
    mixed_words = 0
    for w in word_tokens:
        w_scripts = {_char_script(c) for c in w} - {None}
        if len(w_scripts) >= 2:
            mixed_words += 1
    if len(word_tokens) >= 6 and mixed_words >= 2:
        mixed_ratio = mixed_words / float(len(word_tokens))
        if mixed_ratio >= 0.15:
            script_score = max(script_score, min(1.0, 0.65 + mixed_ratio))
            script_detail = {"sub_reason": "mixed_script_tokens", "mixed_words": mixed_words}

    # 3b. Abrupt language/script jump in the tail (e.g., English -> sudden CJK/Cyrillic burst)
    if len(scripts) >= 40:
        cut = int(len(scripts) * 0.40)
        head_scripts = scripts[:cut]
        tail_scripts = scripts[-cut:]
        head_counts: dict[str, int] = {}
        for s in head_scripts:
            head_counts[s] = head_counts.get(s, 0) + 1
        tail_counts: dict[str, int] = {}
        for s in tail_scripts:
            tail_counts[s] = tail_counts.get(s, 0) + 1

        dominant_head, dominant_head_cnt = max(head_counts.items(), key=lambda kv: kv[1])
        if dominant_head_cnt / float(len(head_scripts)) >= 0.85:
            for s, cnt in tail_counts.items():
                if s != dominant_head and head_counts.get(s, 0) == 0 and cnt >= 8:
                    share = cnt / float(len(tail_scripts))
                    if share >= 0.20:
                        jump_score = min(1.0, 0.65 + share * 0.35)
                        if jump_score > script_score:
                            script_score = jump_score
                            script_detail = {
                                "sub_reason": "abrupt_script_jump",
                                "from_script": dominant_head,
                                "to_script": s,
                                "tail_share": round(share, 3),
                            }

    # 3c. Script soup (4+ distinct scripts with >=3 chars each in a short response)
    if len(stripped) <= 1000:
        counts_all: dict[str, int] = {}
        for s in scripts:
            counts_all[s] = counts_all.get(s, 0) + 1
        active_scripts = [s for s, cnt in counts_all.items() if cnt >= 3]
        if len(active_scripts) >= 4:
            soup_score = 0.80
            if soup_score > script_score:
                script_score = soup_score
                script_detail = {"sub_reason": "multi_script_soup", "scripts": sorted(active_scripts)}

    candidates = [
        (bad_score, {"reason": "bad_or_replacement_chars", "bad_chars": bad_chars, "bad_ratio": round(bad_ratio, 4)}),
        (symbol_score, {"reason": "symbol_soup", "non_alnum_ratio": round(non_alnum_ratio, 4)}),
        (script_score, {"reason": "script_anomaly", **script_detail}),
    ]
    score, detail = max(candidates, key=lambda x: x[0])

    return DiagnosticSignal(
        tag="token_gibberish",
        triggered=score >= threshold,
        score=score,
        threshold=threshold,
        detail=detail if score > 0 else {"reason": "clean"},
    )


def diagnose_item(
    item: ItemDiagnosticInput,
    thresholds: dict[str, float] | None = None,
) -> ItemDiagnosticResult:
    cfg = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    thinking_text, answer_text, unclosed_think = _split_think_and_answer(item)

    empty_sig = detect_empty_output(answer_text, threshold=cfg["empty_output"])
    burnout_sig = detect_thinking_burnout(
        item, thinking_text, answer_text, unclosed_think, threshold=cfg["thinking_burnout"]
    )

    # Check repetition and gibberish on answer_text, falling back to thinking_text if answer is empty
    inspect_text = answer_text if answer_text.strip() else thinking_text
    rep_sig = detect_repetition_loop(inspect_text, threshold=cfg["repetition_loop"])
    gib_sig = detect_token_gibberish(inspect_text, threshold=cfg["token_gibberish"])
    schema_sig = detect_schema_break(item, answer_text, threshold=cfg["schema_break"])

    suppressed = empty_sig.triggered or burnout_sig.triggered or gib_sig.triggered
    drift_sig = detect_context_drift(
        item, answer_text, suppressed_by_collapse=suppressed, threshold=cfg["context_drift"]
    )

    signals = {
        "empty_output": empty_sig,
        "thinking_burnout": burnout_sig,
        "repetition_loop": rep_sig,
        "schema_break": schema_sig,
        "context_drift": drift_sig,
        "token_gibberish": gib_sig,
    }
    tags = [name for name, sig in signals.items() if sig.triggered]
    return ItemDiagnosticResult(tags=tags, signals=signals)


def summarize_job_diagnostics(results: Iterable[ItemDiagnosticResult]) -> dict[str, Any]:
    """Produce a compact job-level summary suitable for a single JSON column in D1/Postgres."""
    items = list(results)
    total = len(items)
    tag_counts: dict[str, int] = {k: 0 for k in DEFAULT_THRESHOLDS}
    max_scores: dict[str, float] = {k: 0.0 for k in DEFAULT_THRESHOLDS}
    flagged = 0

    for res in items:
        if res.tags:
            flagged += 1
        for tag, sig in res.signals.items():
            if sig.triggered:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
            if sig.score > max_scores.get(tag, 0.0):
                max_scores[tag] = round(sig.score, 4)

    tag_rates = {
        k: round(v / float(total), 4) if total > 0 else 0.0
        for k, v in tag_counts.items()
    }
    return {
        "telemetry_version": TELEMETRY_VERSION,
        "total_items": total,
        "flagged_items": flagged,
        "flagged_rate": round(flagged / float(total), 4) if total > 0 else 0.0,
        "tag_counts": tag_counts,
        "tag_rates": tag_rates,
        "max_scores": max_scores,
    }
