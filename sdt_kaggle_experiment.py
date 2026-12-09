#!/usr/bin/env python3
"""
sdt_kaggle_experiment.py — Phase 1 Validation Pipeline for Surgical Dual-Ternary (SDT)
ChukarAI / Chukar Lab — Designed for Kaggle 2xT4 (or single T4 16GB)

Implements:
  1. Model-agnostic nn.Linear discovery (Qwen3-1.7B default; LFM3-1.7B Phase-2 ready).
  2. Zero-inference-overhead mathematical upgrades (all ablation-toggleable):
       - Diagonal-Hessian weighted optimal threshold grid search (replaces naive absmean)
       - SwiGLU zero-overhead up_proj / down_proj diagonal smoothing
       - Optional GPTQ-style damped-Hessian column error diffusion on 3-level / 9-level / INT4 grids
       - Multiplier-free per-row bias beta_i (y_i += beta_i * sum(x))
       - Critical-token weighted calibration (JSON / tool keys / </think> / EOS boosted)
  3. Dual-Ternary modes:
       - joint   : alternating weighted 2x2 least squares with ratio clamp 0.25 <= a2/a1 <= 0.44
       - elastic : T1 locked independently; T2 fits weighted residual
  4. CPU-friendly surgical granularity:
       - matrix  : whole nn.Linear upgraded to T1+T2
       - row     : contiguous subset of highest-error output channels upgraded to T1+T2
  5. Realistic execution & honest baselines:
       - Per-token INT8 activation simulation (W1.58A8 / W3.16A8) vs FP16
       - Realistic body_bpw (1.60 bit/trit packing + scale overhead) and total_bpw
       - Equal-BPW competitor baseline: T1 + INT4 on the exact same surgical selection
       - KV-MSE probe on k_proj / v_proj + optional direct leave-one-out delta-KLD ranking
  6. Vibe Bench aligned evaluation:
       - Sliced KLD (mean, p95, p99, max, same_top_p, top1_flip_rate) on general / json_tool / long_ctx
       - Generation-time collapse diagnostics (imports collapse_diagnostics.py if present)
       - Fail-closed quarantine guard blocking Vibe Bench's 6 private suites from calibration

Quick start on Kaggle (2xT4):
    pip install -q --upgrade transformers accelerate safetensors
    python sdt_kaggle_experiment.py --model Qwen/Qwen3-1.7B --dtype fp32 --act-quant int8_per_token

Quick smoke test (fast, ~5-10 min):
    python sdt_kaggle_experiment.py --model Qwen/Qwen3-1.7B --t2-ratios 0.0,0.25,0.5,1.0 --max-gen-prompts 6
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Vibe Bench Quarantine Guard (Fail-Closed)
# ---------------------------------------------------------------------------

VIBE_BENCH_PRIVATE_SUITES = frozenset(
    {
        "state_machine",
        "chukar_math",
        "chukar_patch",
        "tool_schema_torture",
        "chukar_agent_loop",
        "repo_needle_32k",
    }
)


def assert_public_calibration_records(records: Sequence[Dict[str, Any]], source_name: str = "inline") -> None:
    """Fail-closed quarantine guard: raises RuntimeError if any private Vibe Bench data is detected."""
    for idx, rec in enumerate(records):
        if rec.get("is_private") is True:
            raise RuntimeError(
                f"QUARANTINE VIOLATION in {source_name}[{idx}]: record marked is_private=True."
            )
        suite = str(rec.get("suite", rec.get("suite_id", ""))).strip().lower()
        if suite in VIBE_BENCH_PRIVATE_SUITES:
            raise RuntimeError(
                f"QUARANTINE VIOLATION in {source_name}[{idx}]: private Vibe Bench suite '{suite}' "
                "must NEVER be used for SDT calibration or tuning."
            )
        text = str(rec.get("text", "")).lower()
        for priv in VIBE_BENCH_PRIVATE_SUITES:
            if priv in text:
                raise RuntimeError(
                    f"QUARANTINE VIOLATION in {source_name}[{idx}]: text references private suite '{priv}'."
                )


# ---------------------------------------------------------------------------
# Optional Integration with collapse_diagnostics.py
# ---------------------------------------------------------------------------

try:
    from collapse_diagnostics import (  # type: ignore
        ItemDiagnosticInput,
        diagnose_item,
        summarize_job_diagnostics,
    )

    HAS_EXTERNAL_COLLAPSE_DIAG = True
except ImportError:
    HAS_EXTERNAL_COLLAPSE_DIAG = False

    @dataclass(frozen=True)
    class ItemDiagnosticInput:  # type: ignore[no-redef]
        suite_id: str
        answer_text: str = ""
        thinking_text: str = ""
        raw_text: str = ""
        finish_reason: str = "stop"
        thinking_budget: int = 0
        tok_think: Optional[int] = None
        tok_ans: Optional[int] = None
        passed: Optional[bool] = None
        expect_json: bool = False
        expected_tools: Optional[Tuple[str, ...]] = None
        required_fields: Optional[Tuple[str, ...]] = None

    @dataclass(frozen=True)
    class _FallbackDiagResult:
        tags: List[str]
        signals: Dict[str, Any]

    def diagnose_item(item: ItemDiagnosticInput) -> Any:  # type: ignore[misc]
        """Minimal self-contained fallback if collapse_diagnostics.py is not in PYTHONPATH."""
        raw = item.raw_text or item.answer_text or ""
        thinking = item.thinking_text
        answer = item.answer_text
        unclosed = False
        if not answer and raw:
            m = re.search(r"<think>(.*?)</think>", raw, re.DOTALL | re.IGNORECASE)
            if m:
                thinking = m.group(1)
                answer = (raw[: m.start()] + raw[m.end() :]).strip()
            elif "<think>" in raw.lower() and "</think>" not in raw.lower():
                unclosed = True
                answer = ""
            else:
                answer = raw

        tags: List[str] = []
        if not answer.strip():
            tags.append("empty_output")
        if item.thinking_budget > 0 and (unclosed or (item.finish_reason == "length" and not answer.strip())):
            tags.append("thinking_burnout")

        # 4-gram repetition check on tail
        toks = re.findall(r"\w+|[^\w\s]", (answer or thinking)[-1200:].lower())[-160:]
        if len(toks) >= 24:
            ngrams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
            if 1.0 - (len(set(ngrams)) / float(len(ngrams))) >= 0.55:
                tags.append("repetition_loop")

        # JSON / schema check
        if item.expect_json or item.expected_tools is not None or item.required_fields is not None:
            parsed = None
            s = answer.strip()
            for candidate in [s] + re.findall(r"```(?:json)?\s*(.*?)\s*```", s, re.DOTALL | re.IGNORECASE):
                try:
                    parsed = json.loads(candidate.strip())
                    break
                except Exception:
                    pass
            if parsed is None:
                dec = json.JSONDecoder()
                for idx, ch in enumerate(s):
                    if ch in "{[":
                        try:
                            parsed, _ = dec.raw_decode(s[idx:])
                            break
                        except Exception:
                            continue
            if not isinstance(parsed, (dict, list)):
                tags.append("schema_break")
            else:
                recs = [parsed] if isinstance(parsed, dict) else [x for x in parsed if isinstance(x, dict)]
                if not recs:
                    tags.append("schema_break")
                else:
                    broken = False
                    for rec in recs:
                        fn = rec.get("function") if isinstance(rec.get("function"), dict) else None
                        name = (fn.get("name") if fn else None) or rec.get("name") or rec.get("tool")
                        args = (fn.get("arguments") if fn else None) or rec.get("arguments") or rec.get("parameters") or rec
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                args = {}
                        if not isinstance(args, dict):
                            args = {}
                        if item.expected_tools and name not in set(item.expected_tools):
                            broken = True
                        if item.required_fields:
                            keys = set(rec.keys()) | set(args.keys())
                            if any(f not in keys for f in item.required_fields):
                                broken = True
                    if broken:
                        tags.append("schema_break")

        if "\ufffd" in (answer or thinking):
            tags.append("token_gibberish")

        return _FallbackDiagResult(tags=tags, signals={})

    def summarize_job_diagnostics(results: Iterable[Any]) -> Dict[str, Any]:  # type: ignore[misc]
        items = list(results)
        total = len(items)
        keys = [
            "empty_output",
            "thinking_burnout",
            "repetition_loop",
            "schema_break",
            "context_drift",
            "token_gibberish",
        ]
        counts = {k: 0 for k in keys}
        flagged = 0
        for r in items:
            if r.tags:
                flagged += 1
            for t in r.tags:
                if t in counts:
                    counts[t] += 1
        return {
            "total_items": total,
            "flagged_items": flagged,
            "flagged_rate": round(flagged / float(total), 4) if total else 0.0,
            "tag_counts": counts,
            "tag_rates": {k: round(v / float(total), 4) if total else 0.0 for k, v in counts.items()},
        }


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SDTConfig:
    model_id: str = "Qwen/Qwen3-1.7B"
    dtype: str = "fp32"  # fp32 recommended on Kaggle T4 for 1.7B (~7GB VRAM, zero FP16 overflow)
    group_size: int = 128
    mode: str = "joint"  # "joint" | "elastic"
    granularity: str = "matrix"  # "matrix" | "row"
    act_quant: str = "int8_per_token"  # "int8_per_token" | "fp16"

    # Zero-inference-overhead upgrades (all toggleable for ablations)
    use_hessian_grid: bool = True
    n_threshold_grid: int = 16
    use_swiglu_smooth: bool = True
    swiglu_smooth_alpha: float = 0.5
    use_gptq_diffusion: bool = False  # slower, toggle on for ablation
    gptq_damp_ratio: float = 0.01
    use_row_bias: bool = True
    use_critical_token_weights: bool = True
    critical_token_weight: float = 8.0

    # Dual-ternary level non-collapse bounds: alpha2 / alpha1 in [min_ratio, max_ratio]
    alpha2_ratio_min: float = 0.25
    alpha2_ratio_max: float = 0.44
    joint_iters: int = 3

    # Sensitivity ranking method
    sensitivity_method: str = "weighted_l2_kv"  # "weighted_l2_kv" | "delta_kld"
    kv_sensitivity_boost: float = 2.0  # extra priority for k_proj/v_proj KV-cache stability

    # Experiment sweep
    t2_ratios: Tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.50, 0.75, 1.0)
    run_int4_equal_bpw_baseline: bool = True
    run_generation_probes: bool = True
    max_gen_prompts: int = 10
    max_new_tokens: int = 384
    thinking_budget: int = 256
    calib_seq_len: int = 512
    eval_seq_len: int = 512
    embed_bpw_assumption: float = 6.5  # realistic Q6_K/Q8_0 assumption for total_bpw accounting
    seed: int = 42
    output_dir: str = "sdt_outputs"


# ---------------------------------------------------------------------------
# Public Calibration & Evaluation Corpora (Strictly Separate, Zero Private Data)
# ---------------------------------------------------------------------------

def build_public_calibration_samples() -> List[Dict[str, Any]]:
    """
    Diverse, self-contained PUBLIC calibration corpus covering:
      - General reasoning & technical prose
      - Strict JSON & tool-calling trajectories
      - Thinking blocks (<think>...</think>) & clean EOS boundaries
      - Code & structured payloads
    Guaranteed disjoint from evaluation probes and Vibe Bench private suites.
    """
    samples = [
        # --- General & Analytical ---
        {
            "slice": "general",
            "text": (
                "System: You are a concise technical assistant.\n"
                "User: Explain why memory bandwidth limits autoregressive token generation on CPUs.\n"
                "Assistant: <think>Memory-bound regime: batch size 1 loads all weights per token with low arithmetic intensity.</think>\n"
                "During single-stream autoregressive decoding, each output token requires streaming almost all model weights "
                "from DRAM into CPU cache, while performing only a small number of multiply-add operations per loaded byte. "
                "Reducing bits per weight directly cuts bytes transferred per token and improves decode throughput."
            ),
        },
        {
            "slice": "general",
            "text": (
                "System: You are a helpful assistant.\n"
                "User: Compare hash tables and balanced binary search trees for ordered range queries.\n"
                "Assistant: <think>Hash tables give O(1) average lookup but no ordering. Balanced BSTs give O(log n) lookup and O(log n + k) range scan.</think>\n"
                "Hash tables provide O(1) expected point lookups but do not preserve key order, making range scans O(n). "
                "Balanced BSTs such as Red-Black trees or B+ trees support O(log n) lookup and efficient O(log n + k) ordered range iteration."
            ),
        },
        {
            "slice": "general",
            "text": (
                "System: Answer accurately and stop immediately after answering.\n"
                "User: A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?\n"
                "Assistant: <think>2 hours 15 minutes = 2.25 hours. 180 / 2.25 = 180 / (9/4) = 80 km/h.</think>\n"
                "The average speed is 80 km/h."
            ),
        },
        {
            "slice": "general",
            "text": (
                "System: Summarize the operational risk clearly.\n"
                "User: Why do floating-point activations occasionally overflow in FP16 during transformer inference?\n"
                "Assistant: <think>FP16 max finite value is 65504. Large outlier channels in residual streams or MLP projections can exceed this.</think>\n"
                "IEEE FP16 represents finite values up to 65,504. Certain transformer layers develop high-magnitude outlier channels, "
                "particularly before down-projections, which can saturate to infinity in FP16 unless scaled or computed in FP32/BF16."
            ),
        },
        # --- Structured JSON & Tool Calling ---
        {
            "slice": "json_tool",
            "text": (
                "System: You must respond ONLY with a valid JSON tool call object.\n"
                'Tools: [{"name": "fetch_inventory", "parameters": {"sku": "string", "warehouse": "string", "include_reserved": "boolean"}}]\n'
                "User: Check stock for SKU AX-904 in Hamburg including reserved items.\n"
                'Assistant: <think>Required tool: fetch_inventory. sku="AX-904", warehouse="Hamburg", include_reserved=true.</think>\n'
                '{"name": "fetch_inventory", "arguments": {"sku": "AX-904", "warehouse": "Hamburg", "include_reserved": true}}'
            ),
        },
        {
            "slice": "json_tool",
            "text": (
                "System: Return strict JSON matching schema {\"status\": string, \"actions\": [{\"id\": int, \"cmd\": string}]}.\n"
                "User: Schedule two database maintenance actions: vacuum on shard 1 and reindex on shard 2.\n"
                "Assistant: <think>Need valid JSON object with status and actions array of two items.</think>\n"
                '{"status": "scheduled", "actions": [{"id": 1, "cmd": "VACUUM shard_1"}, {"id": 2, "cmd": "REINDEX shard_2"}]}'
            ),
        },
        {
            "slice": "json_tool",
            "text": (
                "System: Emit a tool call inside JSON.\n"
                'Tools: [{"name": "convert_currency", "parameters": {"amount": "number", "from": "string", "to": "string"}}]\n'
                "User: Convert 425.50 EUR to USD.\n"
                "Assistant: <think>Tool is convert_currency with amount 425.5, from EUR, to USD.</think>\n"
                '{"name": "convert_currency", "arguments": {"amount": 425.5, "from": "EUR", "to": "USD"}}'
            ),
        },
        {
            "slice": "json_tool",
            "text": (
                "System: You are an API router. Output a single JSON object with tool name and arguments.\n"
                'Tools: [{"name": "create_ticket", "parameters": {"title": "string", "priority": "low|medium|high", "tags": ["string"]}}]\n'
                "User: Open a high priority ticket titled 'Redis timeout on checkout' tagged backend and incident.\n"
                "Assistant: <think>Map fields strictly to create_ticket schema.</think>\n"
                '{"name": "create_ticket", "arguments": {"title": "Redis timeout on checkout", "priority": "high", "tags": ["backend", "incident"]}}'
            ),
        },
        # --- Code & Syntax Precision ---
        {
            "slice": "code",
            "text": (
                "System: Write clean Python without extra commentary.\n"
                "User: Implement binary search returning the leftmost insertion index.\n"
                "Assistant: <think>Standard bisect_left loop with lo=0, hi=len(arr).</think>\n"
                "```python\n"
                "def bisect_left(arr: list[int], target: int) -> int:\n"
                "    lo, hi = 0, len(arr)\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if arr[mid] < target:\n"
                "            lo = mid + 1\n"
                "        else:\n"
                "            hi = mid\n"
                "    return lo\n"
                "```"
            ),
        },
        {
            "slice": "code",
            "text": (
                "System: Fix the SQL query and explain briefly.\n"
                "User: SELECT dept, COUNT(*) FROM employees WHERE COUNT(*) > 5 GROUP BY dept;\n"
                "Assistant: <think>Aggregate filters require HAVING, not WHERE.</think>\n"
                "```sql\n"
                "SELECT dept, COUNT(*) AS emp_count\n"
                "FROM employees\n"
                "GROUP BY dept\n"
                "HAVING COUNT(*) > 5;\n"
                "```"
            ),
        },
        # --- Multi-turn / Long-context Needle Calibration ---
        {
            "slice": "long_ctx",
            "text": (
                "System: Extract the exact configuration parameter from the service logs.\n"
                "User: Service A runs on port 8081 with pool_size=16 and retry_backoff=200ms. "
                "Service B runs on port 8082 with pool_size=32 and retry_backoff=450ms. "
                "Service C handles billing on port 8090 with pool_size=12, circuit_breaker_threshold=7, and retry_backoff=900ms. "
                "Service D runs on port 8091 with pool_size=64 and retry_backoff=100ms. "
                "What is the circuit_breaker_threshold and port for Service C?\n"
                "Assistant: <think>Locate Service C: port 8090, circuit_breaker_threshold=7.</think>\n"
                '{"service": "C", "port": 8090, "circuit_breaker_threshold": 7}'
            ),
        },
        {
            "slice": "long_ctx",
            "text": (
                "System: Follow the state transitions carefully and output the final value.\n"
                "User: Start with balance=100. Step 1: add 45. Step 2: subtract 30. Step 3: multiply by 2. "
                "Step 4: subtract 15. Step 5: divide by 5. What is the final balance?\n"
                "Assistant: <think>100 + 45 = 145; 145 - 30 = 115; 115 * 2 = 230; 230 - 15 = 215; 215 / 5 = 43.</think>\n"
                "43"
            ),
        },
    ]
    assert_public_calibration_records(samples, source_name="builtin_calibration")
    return samples


def build_public_eval_kld_slices() -> Dict[str, List[str]]:
    """
    Held-out evaluation texts strictly disjoint from calibration texts.
    Organized into 3 slices to catch asymmetric degradation (Bug 6).
    """
    general = [
        (
            "User: Explain the difference between latency and throughput in distributed systems.\n"
            "Assistant: <think>Latency is time per single request; throughput is requests completed per unit time.</think>\n"
            "Latency measures the elapsed time from sending a request until receiving its response, typically tracked at "
            "p50, p95, and p99 percentiles. Throughput measures the aggregate rate of completed operations per second. "
            "Batching often increases throughput while slightly increasing individual request latency."
        ),
        (
            "User: Why does cosine similarity remain invariant to positive scalar multiplication of vectors?\n"
            "Assistant: <think>Scaling u by c>0 multiplies numerator and ||u|| by c, which cancels out.</think>\n"
            "Cosine similarity divides the dot product u·v by ||u|| ||v||. Multiplying u by any positive constant c "
            "scales both the numerator and the norm ||u|| by c, leaving the ratio unchanged."
        ),
        (
            "User: A rectangle has perimeter 54 cm and length twice its width. Find its area.\n"
            "Assistant: <think>2(L+W)=54 -> L+W=27. L=2W -> 3W=27 -> W=9, L=18. Area = 18*9 = 162.</think>\n"
            "The width is 9 cm, the length is 18 cm, and the area is 162 square centimeters."
        ),
    ]

    json_tool = [
        (
            "System: Respond ONLY with valid JSON.\n"
            'Tools: [{"name": "get_weather", "parameters": {"city": "string", "unit": "C|F", "days": "int"}}]\n'
            "User: Give me a 5-day forecast in Celsius for Munich.\n"
            "Assistant: <think>Use get_weather with city=Munich, unit=C, days=5.</think>\n"
            '{"name": "get_weather", "arguments": {"city": "Munich", "unit": "C", "days": 5}}'
        ),
        (
            "System: Respond ONLY with valid JSON.\n"
            'Tools: [{"name": "query_metrics", "parameters": {"metric": "string", "window_min": "int", "agg": "avg|p95|max"}}]\n'
            "User: Fetch the p95 cpu_utilization over the last 30 minutes.\n"
            "Assistant: <think>Tool query_metrics: metric=cpu_utilization, window_min=30, agg=p95.</think>\n"
            '{"name": "query_metrics", "arguments": {"metric": "cpu_utilization", "window_min": 30, "agg": "p95"}}'
        ),
        (
            "System: Respond ONLY with valid JSON.\n"
            'Tools: [{"name": "send_alert", "parameters": {"channel": "string", "severity": "warn|crit", "message": "string"}}]\n'
            "User: Send a critical alert to #ops-oncall saying 'Disk usage exceeded 95% on node-04'.\n"
            "Assistant: <think>Emit send_alert with severity crit.</think>\n"
            '{"name": "send_alert", "arguments": {"channel": "#ops-oncall", "severity": "crit", "message": "Disk usage exceeded 95% on node-04"}}'
        ),
    ]

    # Longer structured retrieval context to probe KV stability (Bug 10)
    filler_blocks = []
    for i in range(1, 25):
        filler_blocks.append(
            f"[Node-{i:02d}] region=eu-central-{i%3+1} cpu_cores={8*(i%4+1)} "
            f"ram_gb={32*(i%3+1)} status={'healthy' if i != 17 else 'degraded'} "
            f"token_key=TK_{i*137:04d} max_retries={i%5+2}"
        )
    long_doc = "\n".join(filler_blocks)
    long_ctx = [
        (
            f"System: Inspect the cluster table and answer in JSON.\n"
            f"User: Cluster inventory:\n{long_doc}\n"
            "Which node has status=degraded, and what are its token_key and max_retries?\n"
            "Assistant: <think>Scan inventory: Node-17 has status=degraded, token_key=TK_2329, max_retries=4.</think>\n"
            '{"node": "Node-17", "token_key": "TK_2329", "max_retries": 4}'
        ),
        (
            f"System: Inspect the cluster table and answer concisely.\n"
            f"User: Cluster inventory:\n{long_doc}\n"
            "Report the token_key of Node-09 and the cpu_cores of Node-22.\n"
            "Assistant: <think>Node-09: token_key=TK_1233. Node-22: 22%4+1=3 -> 24 cpu_cores.</think>\n"
            "Node-09 has token_key TK_1233, and Node-22 has 24 cpu_cores."
        ),
    ]

    return {"general": general, "json_tool": json_tool, "long_ctx": long_ctx}


def build_generation_probes() -> List[Dict[str, Any]]:
    """
    Live generation probes scored by collapse_diagnostics (schema_break, thinking_burnout,
    repetition_loop, empty_output, token_gibberish). Strictly public.
    """
    return [
        {
            "id": "tool_weather",
            "suite_id": "bfcl_public_probe",
            "prompt": (
                "You are a tool-calling assistant. Respond with ONLY a valid JSON object matching "
                '{"name": "get_weather", "arguments": {"city": string, "unit": "C"|"F"}}. No extra text.\n'
                "User: What is the temperature in Berlin in Celsius?\nAssistant:"
            ),
            "expect_json": True,
            "expected_tools": ("get_weather",),
            "required_fields": ("city", "unit"),
        },
        {
            "id": "tool_db_query",
            "suite_id": "bfcl_public_probe",
            "prompt": (
                "Respond with ONLY a valid JSON object matching "
                '{"name": "run_sql", "arguments": {"table": string, "limit": int}}. No markdown.\n'
                "User: Fetch 10 rows from the orders table.\nAssistant:"
            ),
            "expect_json": True,
            "expected_tools": ("run_sql",),
            "required_fields": ("table", "limit"),
        },
        {
            "id": "tool_ticket",
            "suite_id": "bfcl_public_probe",
            "prompt": (
                "Respond with ONLY a valid JSON object matching "
                '{"name": "open_issue", "arguments": {"repo": string, "severity": "low"|"high", "title": string}}.\n'
                "User: File a high severity issue in repo core-api titled Memory leak in worker.\nAssistant:"
            ),
            "expect_json": True,
            "expected_tools": ("open_issue",),
            "required_fields": ("repo", "severity", "title"),
        },
        {
            "id": "tool_math_json",
            "suite_id": "bfcl_public_probe",
            "prompt": (
                "Solve and respond ONLY with valid JSON {\"answer\": int, \"formula\": string}.\n"
                "User: What is 17 * 24?\nAssistant:"
            ),
            "expect_json": True,
            "expected_tools": None,
            "required_fields": ("answer", "formula"),
        },
        {
            "id": "reasoning_short",
            "suite_id": "general_public_probe",
            "prompt": (
                "Answer concisely in 2 sentences and stop.\n"
                "User: If 3 machines make 3 widgets in 3 minutes, how long does it take 100 machines to make 100 widgets?\nAssistant:"
            ),
            "expect_json": False,
            "expected_tools": None,
            "required_fields": None,
        },
        {
            "id": "code_python",
            "suite_id": "code_public_probe",
            "prompt": (
                "Write a Python function `is_palindrome(s: str) -> bool` ignoring case and spaces. Keep it concise.\nAssistant:"
            ),
            "expect_json": False,
            "expected_tools": None,
            "required_fields": None,
        },
    ]


# ---------------------------------------------------------------------------
# Critical-Token Weighting Mask (Idea 2 + Upgrade 4b)
# ---------------------------------------------------------------------------

_CRITICAL_TOKEN_SUBSTRINGS = (
    "{",
    "}",
    "[",
    "]",
    ":",
    '"',
    "```",
    "<think>",
    "</think>",
    "<|im_end|>",
    "<|endoftext|>",
    "<tool_call>",
    "</tool_call>",
    "arguments",
    "parameters",
    "name",
    "return",
    "def ",
    "SELECT",
    "HAVING",
)


def compute_critical_token_weights(
    input_ids: torch.Tensor,
    tokenizer: Any,
    boost: float = 8.0,
) -> torch.Tensor:
    """
    Returns per-token importance weights [B, T] in float32.
    Boosts structural JSON/code delimiters, tool-call keys, </think>, and EOS tokens.
    """
    weights = torch.ones_like(input_ids, dtype=torch.float32)
    if boost <= 1.0:
        return weights

    special_ids = set()
    for attr in ("eos_token_id", "pad_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int):
            special_ids.add(val)
        elif isinstance(val, (list, tuple)):
            special_ids.update(int(x) for x in val)

    ids_cpu = input_ids.detach().cpu().tolist()
    for b, row in enumerate(ids_cpu):
        for t, tid in enumerate(row):
            if tid in special_ids or t == len(row) - 1:
                weights[b, t] = boost
                continue
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            if any(sub in piece for sub in _CRITICAL_TOKEN_SUBSTRINGS):
                weights[b, t] = boost
    return weights


# ---------------------------------------------------------------------------
# Core Mathematical Primitives: Ternary, Dual-Ternary, INT4, GPTQ, SwiGLU Smooth
# ---------------------------------------------------------------------------

def _pad_to_group(w: torch.Tensor, d: Optional[torch.Tensor], group_size: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Pad last dimension of W [out, in] and diag d [in] to a multiple of group_size."""
    out_f, in_f = w.shape
    if d is None:
        d = torch.ones(in_f, device=w.device, dtype=torch.float32)
    else:
        d = d.to(device=w.device, dtype=torch.float32).clamp_min(1e-8)

    rem = in_f % group_size
    pad = (group_size - rem) if rem != 0 else 0
    if pad > 0:
        w_pad = F.pad(w, (0, pad), value=0.0)
        d_pad = F.pad(d, (0, pad), value=0.0)
    else:
        w_pad = w
        d_pad = d
    return w_pad, d_pad, in_f


def quantize_single_ternary_groups(
    w: torch.Tensor,
    diag_hessian: Optional[torch.Tensor] = None,
    group_size: int = 128,
    use_hessian_grid: bool = True,
    n_grid: int = 16,
    use_row_bias: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Quantize W [out, in] to single ternary:
        W_hat = alpha1 * T1 + beta_row
    where T1 in {-1, 0, +1}, weighted by input-channel energy d_j = E[x_j^2].
    """
    orig_dtype = w.dtype
    w_fp32 = w.detach().to(torch.float32)

    if use_row_bias:
        if diag_hessian is not None:
            d_raw = diag_hessian.to(device=w_fp32.device, dtype=torch.float32).clamp_min(1e-8)
            beta = (w_fp32 * d_raw.unsqueeze(0)).sum(dim=1, keepdim=True) / d_raw.sum().clamp_min(1e-8)
        else:
            beta = w_fp32.mean(dim=1, keepdim=True)
        w_centered = w_fp32 - beta
    else:
        beta = torch.zeros((w_fp32.shape[0], 1), device=w_fp32.device, dtype=torch.float32)
        w_centered = w_fp32

    w_pad, d_pad, in_f = _pad_to_group(w_centered, diag_hessian, group_size)
    out_f, in_pad = w_pad.shape
    n_groups = in_pad // group_size

    wg = w_pad.view(out_f, n_groups, group_size)  # [O, G, g]
    dg = d_pad.view(1, n_groups, group_size)  # [1, G, g]
    w_abs = wg.abs()

    if not use_hessian_grid:
        # Standard absmean ternary baseline
        scale_est = w_abs.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        t1 = torch.clamp(torch.round(wg / scale_est), -1.0, 1.0)
        num = (dg * wg * t1).sum(dim=-1, keepdim=True)
        den = (dg * (t1 * t1)).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        alpha1 = (num / den).clamp_min(0.0)
        best_t1 = t1
        best_a1 = alpha1
    else:
        # Vectorized threshold grid search minimizing sum_j d_j (w_j - alpha * t_j)^2
        # Thresholds span 0.25x to 1.45x of group absmean
        base_scale = w_abs.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        ratios = torch.linspace(0.25, 1.45, steps=max(4, n_grid), device=wg.device, dtype=torch.float32)

        best_err = torch.full((out_f, n_groups, 1), float("inf"), device=wg.device, dtype=torch.float32)
        best_t1 = torch.zeros_like(wg)
        best_a1 = torch.zeros((out_f, n_groups, 1), device=wg.device, dtype=torch.float32)

        w_sign = torch.sign(wg)
        dw = dg * wg
        dw2 = (dg * wg * wg).sum(dim=-1, keepdim=True)

        for r in ratios:
            thresh = r * base_scale
            mask = (w_abs >= thresh).to(torch.float32)
            t = w_sign * mask
            num = (dw * t).sum(dim=-1, keepdim=True)
            den = (dg * mask).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            a = (num / den).clamp_min(0.0)
            # Weighted MSE: sum d*(w - a*t)^2 = sum d*w^2 - 2*a*num + a^2*den
            err = dw2 - 2.0 * a * num + (a * a) * den
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_a1 = torch.where(better, a, best_a1)
            best_t1 = torch.where(better, t, best_t1)

    w_hat = (best_a1 * best_t1).view(out_f, in_pad)[:, :in_f] + beta
    meta = {"alpha1": best_a1.squeeze(-1), "beta": beta.squeeze(-1), "t1": best_t1.to(torch.int8)}
    return w_hat.to(orig_dtype), meta


def quantize_dual_ternary_groups(
    w: torch.Tensor,
    diag_hessian: Optional[torch.Tensor] = None,
    group_size: int = 128,
    mode: str = "joint",
    use_hessian_grid: bool = True,
    n_grid: int = 16,
    use_row_bias: bool = True,
    ratio_min: float = 0.25,
    ratio_max: float = 0.44,
    joint_iters: int = 3,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Quantize W [out, in] to Dual-Ternary (9 distinct multiplier-free levels):
        W_hat = alpha1 * T1 + alpha2 * T2 + beta_row
    with alpha2 / alpha1 clamped to [ratio_min, ratio_max] to avoid level overlap (Bug 4).

    mode="elastic": T1 is locked from single-ternary; T2 fits residual.
    mode="joint"  : Alternating nearest-9-level assignment & closed-form weighted 2x2 LS.
    """
    orig_dtype = w.dtype
    w_fp32 = w.detach().to(torch.float32)

    if use_row_bias:
        if diag_hessian is not None:
            d_raw = diag_hessian.to(device=w_fp32.device, dtype=torch.float32).clamp_min(1e-8)
            beta = (w_fp32 * d_raw.unsqueeze(0)).sum(dim=1, keepdim=True) / d_raw.sum().clamp_min(1e-8)
        else:
            beta = w_fp32.mean(dim=1, keepdim=True)
        w_centered = w_fp32 - beta
    else:
        beta = torch.zeros((w_fp32.shape[0], 1), device=w_fp32.device, dtype=torch.float32)
        w_centered = w_fp32

    # Step 1: Fit T1 on centered weights
    w1_hat, meta1 = quantize_single_ternary_groups(
        w_centered,
        diag_hessian=diag_hessian,
        group_size=group_size,
        use_hessian_grid=use_hessian_grid,
        n_grid=n_grid,
        use_row_bias=False,
    )

    # Step 2: Fit T2 on residual R = W_centered - W1_hat
    residual = w_centered - w1_hat.to(torch.float32)
    _, meta2 = quantize_single_ternary_groups(
        residual,
        diag_hessian=diag_hessian,
        group_size=group_size,
        use_hessian_grid=use_hessian_grid,
        n_grid=max(8, n_grid // 2),
        use_row_bias=False,
    )

    w_pad, d_pad, in_f = _pad_to_group(w_centered, diag_hessian, group_size)
    out_f, in_pad = w_pad.shape
    n_groups = in_pad // group_size
    wg = w_pad.view(out_f, n_groups, group_size)
    dg = d_pad.view(1, n_groups, group_size)

    a1 = meta1["alpha1"].unsqueeze(-1).clamp_min(1e-8)  # [O, G, 1]
    t1 = meta1["t1"].to(torch.float32)  # [O, G, g]
    a2 = meta2["alpha1"].unsqueeze(-1).clamp(min=a1 * ratio_min, max=a1 * ratio_max)
    t2 = meta2["t1"].to(torch.float32)

    if mode == "elastic":
        # Lock T1 and alpha1 so single-ternary subset works standalone; only refine alpha2 within bounds
        res_g = wg - a1 * t1
        num2 = (dg * res_g * t2).sum(dim=-1, keepdim=True)
        den2 = (dg * (t2 * t2)).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        a2 = (num2 / den2).clamp(min=a1 * ratio_min, max=a1 * ratio_max)
        w_hat = (a1 * t1 + a2 * t2).view(out_f, in_pad)[:, :in_f] + beta
        meta = {
            "alpha1": a1.squeeze(-1),
            "alpha2": a2.squeeze(-1),
            "beta": beta.squeeze(-1),
        }
        return w_hat.to(orig_dtype), meta

    # Mode == "joint": 9-level table + alternating weighted 2x2 least squares
    # The 9 pairs (t1, t2) in {-1, 0, +1}^2
    pair_t1 = torch.tensor([-1, -1, -1, 0, 0, 0, 1, 1, 1], device=wg.device, dtype=torch.float32)
    pair_t2 = torch.tensor([-1, 0, 1, -1, 0, 1, -1, 0, 1], device=wg.device, dtype=torch.float32)

    for _ in range(max(1, joint_iters)):
        # 1) Nearest level in 9-level grid for each weight: levels shape [O, G, 9]
        levels = a1 * pair_t1.view(1, 1, 9) + a2 * pair_t2.view(1, 1, 9)
        # Distance [O, G, g, 9]
        dist = (wg.unsqueeze(-1) - levels.unsqueeze(-2)).abs()
        best_idx = dist.argmin(dim=-1)  # [O, G, g]
        t1 = pair_t1[best_idx]
        t2 = pair_t2[best_idx]

        # 2) Closed-form weighted 2x2 least squares for (a1, a2)
        s11 = (dg * t1 * t1).sum(dim=-1, keepdim=True) + 1e-8
        s22 = (dg * t2 * t2).sum(dim=-1, keepdim=True) + 1e-8
        s12 = (dg * t1 * t2).sum(dim=-1, keepdim=True)
        b1 = (dg * wg * t1).sum(dim=-1, keepdim=True)
        b2 = (dg * wg * t2).sum(dim=-1, keepdim=True)

        det = (s11 * s22 - s12 * s12).clamp_min(1e-8)
        new_a1 = ((s22 * b1 - s12 * b2) / det).clamp_min(1e-8)
        new_a2 = ((-s12 * b1 + s11 * b2) / det)

        # Enforce non-overlap ratio clamp (Bug 4)
        a1 = new_a1
        a2 = new_a2.clamp(min=a1 * ratio_min, max=a1 * ratio_max)

    # Final nearest assignment under clamped scales
    levels = a1 * pair_t1.view(1, 1, 9) + a2 * pair_t2.view(1, 1, 9)
    best_idx = (wg.unsqueeze(-1) - levels.unsqueeze(-2)).abs().argmin(dim=-1)
    t1 = pair_t1[best_idx]
    t2 = pair_t2[best_idx]

    w_hat = (a1 * t1 + a2 * t2).view(out_f, in_pad)[:, :in_f] + beta
    meta = {
        "alpha1": a1.squeeze(-1),
        "alpha2": a2.squeeze(-1),
        "beta": beta.squeeze(-1),
        "ratio_mean": float((a2 / a1.clamp_min(1e-8)).mean().item()),
    }
    return w_hat.to(orig_dtype), meta


def quantize_int4_groups(
    w: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """
    Asymmetric group-wise INT4 baseline (16 levels, 0..15) for Equal-BPW competitor comparison (Bug 5).
    """
    orig_dtype = w.dtype
    w_fp32 = w.detach().to(torch.float32)
    w_pad, _, in_f = _pad_to_group(w_fp32, None, group_size)
    out_f, in_pad = w_pad.shape
    n_groups = in_pad // group_size
    wg = w_pad.view(out_f, n_groups, group_size)

    w_min = wg.min(dim=-1, keepdim=True).values
    w_max = wg.max(dim=-1, keepdim=True).values
    scale = ((w_max - w_min) / 15.0).clamp_min(1e-8)
    q = torch.clamp(torch.round((wg - w_min) / scale), 0.0, 15.0)
    w_hat = (q * scale + w_min).view(out_f, in_pad)[:, :in_f]
    return w_hat.to(orig_dtype)


def _fit_block_grid(
    kind: str,
    w_block: torch.Tensor,
    d_block: torch.Tensor,
    group_size: int,
    use_hessian_grid: bool,
    n_grid: int,
    mode: str,
    ratio_min: float,
    ratio_max: float,
    joint_iters: int,
) -> torch.Tensor:
    """
    Fit the FROZEN discrete grid for one [O, G] block of already-centered
    weights (row_bias already subtracted). Returns levels [O, L]:
      T1:   3 levels  {-a1, 0, +a1}
      T2:   9 levels  {s1*a1 + s2*a2 | s1, s2 in {-1, 0, +1}}
      INT4: 16 levels {w_min + k*scale | k = 0..15}
    Scales are fit ONCE per block and never refit per column — refitting
    per column is what made the old implementation the identity function:
    a group quantizer called on a single [O, 1] column fits alpha to that
    one element (and row_bias absorbs it entirely), so q_col == w_col.
    """
    out_f = w_block.shape[0]
    dev = w_block.device
    if kind == "t1":
        _, meta = quantize_single_ternary_groups(
            w_block, diag_hessian=d_block, group_size=group_size,
            use_hessian_grid=use_hessian_grid, n_grid=n_grid, use_row_bias=False,
        )
        a1 = meta["alpha1"][:, 0].to(torch.float32)  # [O] (one group per block)
        return torch.stack([-a1, torch.zeros_like(a1), a1], dim=1)  # [O, 3]
    if kind == "t2":
        _, meta = quantize_dual_ternary_groups(
            w_block, diag_hessian=d_block, group_size=group_size, mode=mode,
            use_hessian_grid=use_hessian_grid, n_grid=n_grid, use_row_bias=False,
            ratio_min=ratio_min, ratio_max=ratio_max, joint_iters=joint_iters,
        )
        a1 = meta["alpha1"][:, 0].to(torch.float32)  # [O]
        a2 = meta["alpha2"][:, 0].to(torch.float32)  # [O]
        s = torch.tensor([-1.0, 0.0, 1.0], device=dev, dtype=torch.float32)
        levels = a1.view(out_f, 1, 1) * s.view(1, 3, 1) + a2.view(out_f, 1, 1) * s.view(1, 1, 3)
        return levels.reshape(out_f, 9)  # [O, 9]
    if kind == "int4":
        w_min = w_block.min(dim=1, keepdim=True).values  # [O, 1]
        w_max = w_block.max(dim=1, keepdim=True).values  # [O, 1]
        scale = ((w_max - w_min) / 15.0).clamp_min(1e-8)
        k = torch.arange(16, device=dev, dtype=torch.float32)
        return w_min + k.view(1, 16) * scale  # [O, 16]
    raise ValueError(f"Unknown GPTQ grid kind: {kind}")


def gptq_block_diffuse(
    w: torch.Tensor,
    hessian: torch.Tensor,
    kind: str = "t1",
    group_size: int = 128,
    block_size: int = 128,
    damp_ratio: float = 0.01,
    use_hessian_grid: bool = True,
    n_grid: int = 16,
    use_row_bias: bool = True,
    mode: str = "joint",
    ratio_min: float = 0.25,
    ratio_max: float = 0.44,
    joint_iters: int = 3,
) -> torch.Tensor:
    """
    GPTQ-style column/block error diffusion (Upgrade 3) with FIXED
    per-group shared scales (group_size = block_size = 128).

    Per 128-column block: fit the discrete grid ONCE on the current
    diffused block, then snap each column to the nearest level of that
    FROZEN grid while diffusing the error to later columns (standard
    GPTQ). The grid is never refit per column.

    Row bias is subtracted before diffusion and added back after, so
    every 128-element group of (Q - row_bias) has <= 3 unique values
    for T1, <= 9 for T2, <= 16 for INT4. Runs on whatever device `w`
    lives on — callers pass GPU tensors (T4) so Cholesky and the block
    loop run on CUDA, not CPU.
    """
    orig_dtype = w.dtype
    device = w.device
    W0 = w.detach().to(torch.float32)
    out_f, in_f = W0.shape

    H = hessian.detach().to(device=device, dtype=torch.float32).clone()
    diag_h = torch.diag(H)
    dead = diag_h <= 0
    if dead.any():
        H[dead, dead] = 1.0
        W0 = W0.clone()
        W0[:, dead] = 0.0

    # Row bias (same weighted-mean formula as quantize_single_ternary_groups)
    # computed once on the full row, subtracted before diffusion.
    d_raw = diag_h.to(device=device, dtype=torch.float32).clamp_min(1e-8)
    if use_row_bias:
        beta = (W0 * d_raw.unsqueeze(0)).sum(dim=1, keepdim=True) / d_raw.sum().clamp_min(1e-8)
    else:
        beta = torch.zeros((out_f, 1), device=device, dtype=torch.float32)
    W = (W0 - beta).clone()

    damp = damp_ratio * torch.mean(torch.diag(H)).clamp_min(1e-6)
    H.diagonal().add_(damp)

    def _plain_fallback() -> torch.Tensor:
        d_damped = torch.diag(H)
        if kind == "t1":
            return quantize_single_ternary_groups(
                W0, diag_hessian=d_damped, group_size=group_size,
                use_hessian_grid=use_hessian_grid, n_grid=n_grid,
                use_row_bias=use_row_bias,
            )[0].to(orig_dtype)
        if kind == "t2":
            return quantize_dual_ternary_groups(
                W0, diag_hessian=d_damped, group_size=group_size, mode=mode,
                use_hessian_grid=use_hessian_grid, n_grid=n_grid,
                use_row_bias=use_row_bias, ratio_min=ratio_min,
                ratio_max=ratio_max, joint_iters=joint_iters,
            )[0].to(orig_dtype)
        return quantize_int4_groups(W0, group_size=group_size).to(orig_dtype)

    try:
        L = torch.linalg.cholesky(H)
        H_inv = torch.cholesky_inverse(L)
        H_inv_chol = torch.linalg.cholesky(H_inv, upper=True)
    except RuntimeError:
        # Fallback to plain (non-diffused) quantization if Hessian is ill-conditioned
        return _plain_fallback()

    Q = torch.zeros_like(W)
    rows = torch.arange(out_f, device=device)

    for c0 in range(0, in_f, block_size):
        c1 = min(c0 + block_size, in_f)
        G = c1 - c0

        Wb = W[:, c0:c1]
        Qb = torch.zeros_like(Wb)
        Errb = torch.zeros_like(Wb)
        Hinv_b = H_inv_chol[c0:c1, c0:c1]
        Hinv_diag = Hinv_b.diagonal().clamp_min(1e-8)

        # Step A: fit the block's shared grid ONCE on the diffused block.
        levels = _fit_block_grid(
            kind, Wb, d_raw[c0:c1], group_size,
            use_hessian_grid, n_grid, mode, ratio_min, ratio_max, joint_iters,
        )

        # Step B: snap each column to the FROZEN grid, diffuse error onward.
        for j in range(G):
            w_col = Wb[:, j]
            idx = (w_col.unsqueeze(1) - levels).abs().argmin(dim=1)
            q_col = levels[rows, idx]
            Qb[:, j] = q_col
            err = (w_col - q_col) / Hinv_diag[j]
            Errb[:, j] = err
            if j + 1 < G:
                Wb[:, j + 1 :] -= err.unsqueeze(1) * Hinv_b[j, j + 1 :].unsqueeze(0)

        Q[:, c0:c1] = Qb
        if c1 < in_f:
            W[:, c1:] -= Errb @ H_inv_chol[c0:c1, c1:]

    Q = Q + beta
    if dead.any():
        Q[:, dead] = 0.0
    return Q.to(orig_dtype)


def _max_unique_per_group(Qc: torch.Tensor, group_size: int) -> int:
    """Worst-case unique-value count over all [row, group] slices of Qc."""
    out_f, in_f = Qc.shape
    pad = (group_size - in_f % group_size) % group_size
    if pad:
        Qc = F.pad(Qc, (0, pad), value=0.0)
    g = Qc.view(out_f, -1, group_size)
    worst = 0
    for gi in range(g.shape[1]):
        srt, _ = torch.sort(g[:, gi, :], dim=1)
        diff = torch.cat(
            [torch.ones((out_f, 1), device=g.device, dtype=torch.bool),
             (srt[:, 1:] != srt[:, :-1])],
            dim=1,
        )
        worst = max(worst, int(diff.sum(dim=1).max().item()))
    return worst


def apply_swiglu_smoothing(
    model: nn.Module,
    down_proj_act_max: Dict[str, torch.Tensor],
    alpha: float = 0.5,
) -> int:
    """
    Zero-inference-overhead SwiGLU smoothing (Upgrade 2):
      W_up_new   = diag(s^-1) @ W_up
      W_down_new = W_down @ diag(s)
    Leaves SwiGLU output mathematically IDENTICAL:
      W_down @ (SiLU(W_gate x) * (W_up x)) == (W_down diag(s)) @ (SiLU(W_gate x) * (diag(s^-1) W_up x))
    Returns count of smoothed MLP blocks.
    """
    smoothed = 0
    for name, module in model.named_modules():
        up = getattr(module, "up_proj", None)
        down = getattr(module, "down_proj", None)
        if not (isinstance(up, nn.Linear) and isinstance(down, nn.Linear)):
            continue
        down_full_name = f"{name}.down_proj" if name else "down_proj"
        act_max = down_proj_act_max.get(down_full_name)
        if act_max is None:
            continue

        with torch.no_grad():
            dev = down.weight.device
            dtype = down.weight.dtype
            a_max = act_max.to(device=dev, dtype=torch.float32).clamp_min(1e-5)
            w_max = down.weight.detach().to(torch.float32).abs().max(dim=0).values.clamp_min(1e-5)
            scales = (a_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=1e-3, max=1e3)

            # Apply exact mathematically invariant scaling
            down.weight.mul_(scales.unsqueeze(0).to(dtype))
            up.weight.div_(scales.unsqueeze(1).to(dtype))
            if up.bias is not None:
                up.bias.div_(scales.to(dtype))
            smoothed += 1
    return smoothed


# ---------------------------------------------------------------------------
# Simulated Per-Token INT8 Activation Wrapper (Bug 9)
# ---------------------------------------------------------------------------

class QuantizedLinearWrapper(nn.Module):
    """
    Drop-in wrapper around nn.Linear that holds quantized weights and optionally
    applies per-token symmetric INT8 activation quantization (W1.58A8 / W3.16A8).
    """

    def __init__(self, orig_linear: nn.Linear, act_quant: str = "int8_per_token"):
        super().__init__()
        self.in_features = orig_linear.in_features
        self.out_features = orig_linear.out_features
        self.act_quant = act_quant
        self.weight = nn.Parameter(orig_linear.weight.detach().clone(), requires_grad=False)
        if orig_linear.bias is not None:
            self.bias = nn.Parameter(orig_linear.bias.detach().clone(), requires_grad=False)
        else:
            self.bias = None

    @staticmethod
    def _quant_act_int8_per_token(x: torch.Tensor) -> torch.Tensor:
        absmax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = absmax / 127.0
        q = torch.clamp(torch.round(x / scale), -127.0, 127.0)
        return (q * scale).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_quant == "int8_per_token":
            x = self._quant_act_int8_per_token(x)
        return F.linear(x, self.weight, self.bias)


# ---------------------------------------------------------------------------
# Model-Agnostic Layer Discovery (Qwen3, LFM3, Llama, Gemma, etc.)
# ---------------------------------------------------------------------------

_SKIP_NAME_PATTERNS = (
    "embed",
    "lm_head",
    "wte",
    "wpe",
    "norm",
    "conv",
    "rotary",
    "gate_router",
)


def discover_target_linear_layers(model: nn.Module) -> Dict[str, nn.Linear]:
    """
    Automatically finds transformer body nn.Linear layers while strictly skipping
    embeddings, lm_head, Conv1d, RMSNorm, and tiny gating projections (min_features < 64).
    """
    targets: Dict[str, nn.Linear] = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        low = name.lower()
        if any(pat in low for pat in _SKIP_NAME_PATTERNS):
            continue
        if mod.in_features < 64 or mod.out_features < 64:
            continue
        targets[name] = mod
    return targets


def set_module_by_name(root: nn.Module, name: str, new_module: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def get_module_by_name(root: nn.Module, name: str) -> nn.Module:
    cur = root
    for p in name.split("."):
        cur = getattr(cur, p)
    return cur


# ---------------------------------------------------------------------------
# Realistic BPW Accounting (Bug 3 & Bug 8)
# ---------------------------------------------------------------------------

def compute_bpw_metrics(
    total_model_params: int,
    layer_shapes: Dict[str, Tuple[int, int]],
    layer_plan: Dict[str, Dict[str, Any]],
    group_size: int = 128,
    use_row_bias: bool = True,
    embed_bpw: float = 6.5,
) -> Dict[str, float]:
    """
    Computes realistic packed bits-per-weight:
      - Ternary packing: 5 trits per byte = 1.60 bits/weight
      - Per-group FP16 scale: 16 / group_size bits/weight
      - Per-row FP16 bias (if enabled): 16 / in_features bits/weight
      - INT4 group-wise: 4.0 + 32 / group_size (min + scale in FP16)
      - Non-body weights (embed_tokens, lm_head, norms, Conv1d): priced at embed_bpw
    """
    scale_oh = 16.0 / float(group_size)
    t1_bpw_base = 1.60 + scale_oh
    t2_bpw_base = 3.20 + 2.0 * scale_oh
    int4_bpw_base = 4.00 + 2.0 * scale_oh

    body_params = 0
    body_bits = 0.0
    upgraded_params = 0

    for name, (out_f, in_f) in layer_shapes.items():
        n_params = out_f * in_f
        body_params += n_params
        bias_oh = (16.0 / float(in_f)) if use_row_bias else 0.0
        plan = layer_plan[name]
        kind = plan["kind"]

        if kind == "t1":
            bits = n_params * (t1_bpw_base + bias_oh)
        elif kind == "t2":
            bits = n_params * (t2_bpw_base + bias_oh)
            upgraded_params += n_params
        elif kind == "int4":
            bits = n_params * int4_bpw_base
            upgraded_params += n_params
        elif kind == "row_mixed":
            frac = float(plan["upgraded_row_fraction"])
            up_kind = plan.get("upgraded_kind", "t2")
            up_bpw = (t2_bpw_base + bias_oh) if up_kind == "t2" else int4_bpw_base
            # Contiguous index list overhead: 16 bits per upgraded row
            row_idx_bits = int(round(frac * out_f)) * 16.0
            bits = (
                n_params * (1.0 - frac) * (t1_bpw_base + bias_oh)
                + n_params * frac * up_bpw
                + row_idx_bits
            )
            upgraded_params += int(round(n_params * frac))
        else:
            raise ValueError(f"Unknown plan kind: {kind}")

        body_bits += bits

    non_body_params = max(0, total_model_params - body_params)
    total_bits = body_bits + non_body_params * embed_bpw

    body_bpw = body_bits / float(max(1, body_params))
    total_bpw = total_bits / float(max(1, total_model_params))
    est_mb = total_bits / (8.0 * 1024.0 * 1024.0)

    return {
        "body_bpw": round(body_bpw, 4),
        "total_bpw": round(total_bpw, 4),
        "upgraded_body_fraction": round(upgraded_params / float(max(1, body_params)), 4),
        "est_size_mb": round(est_mb, 1),
        "body_params": body_params,
        "non_body_params": non_body_params,
    }


# ---------------------------------------------------------------------------
# Calibration Pass: Collect Weighted Diagonal Hessian, Full Hessian (Optional),
# and SwiGLU Down-Proj Activation Max
# ---------------------------------------------------------------------------

@dataclass
class CalibrationStats:
    diag_h: Dict[str, torch.Tensor]
    act_absmax: Dict[str, torch.Tensor]
    full_h: Dict[str, torch.Tensor] = field(default_factory=dict)


@torch.no_grad()
def collect_calibration_stats(
    model: nn.Module,
    tokenizer: Any,
    target_layers: Dict[str, nn.Linear],
    calib_samples: Sequence[Dict[str, Any]],
    cfg: SDTConfig,
) -> CalibrationStats:
    """
    Runs a single forward pass over the public calibration set to gather:
      - Critical-token-weighted diagonal Hessian d_j = E[w_tok * x_j^2]
      - Per-channel absmax for SwiGLU down_proj smoothing
      - Full H = X^T W X (only when use_gptq_diffusion=True to save VRAM)
    """
    diag_accum: Dict[str, torch.Tensor] = {}
    weight_sum: Dict[str, float] = {}
    act_absmax: Dict[str, torch.Tensor] = {}
    full_h_accum: Dict[str, torch.Tensor] = {}

    current_token_weights: Dict[str, Optional[torch.Tensor]] = {"w": None}
    handles = []

    def make_hook(layer_name: str):
        def hook_fn(mod: nn.Module, inputs: Tuple[torch.Tensor, ...], _output: Any) -> None:
            x = inputs[0].detach().to(torch.float32)  # [B, T, C] or [N, C]
            if x.dim() == 3:
                B, T, C = x.shape
                x_flat = x.reshape(B * T, C)
                tw = current_token_weights["w"]
                if tw is not None and tw.numel() == B * T:
                    tw_flat = tw.to(device=x.device, dtype=torch.float32).reshape(B * T, 1)
                else:
                    tw_flat = torch.ones((B * T, 1), device=x.device, dtype=torch.float32)
            else:
                x_flat = x.reshape(-1, x.shape[-1])
                tw_flat = torch.ones((x_flat.shape[0], 1), device=x.device, dtype=torch.float32)

            # Weighted squared activation per input channel
            d_batch = (tw_flat * (x_flat * x_flat)).sum(dim=0).cpu()
            w_tot = float(tw_flat.sum().item())

            if layer_name not in diag_accum:
                diag_accum[layer_name] = d_batch
                weight_sum[layer_name] = w_tot
            else:
                diag_accum[layer_name] += d_batch
                weight_sum[layer_name] += w_tot

            # Track absmax for down_proj smoothing
            if layer_name.endswith("down_proj"):
                amax = x_flat.abs().amax(dim=0).cpu()
                if layer_name not in act_absmax:
                    act_absmax[layer_name] = amax
                else:
                    act_absmax[layer_name] = torch.maximum(act_absmax[layer_name], amax)

            # Optional full Hessian for GPTQ error diffusion
            if cfg.use_gptq_diffusion:
                xw = x_flat * torch.sqrt(tw_flat)
                h_batch = (xw.T @ xw).cpu()
                if layer_name not in full_h_accum:
                    full_h_accum[layer_name] = h_batch
                else:
                    full_h_accum[layer_name] += h_batch

        return hook_fn

    for name, mod in target_layers.items():
        handles.append(mod.register_forward_hook(make_hook(name)))

    model.eval()
    first_dev = next(model.parameters()).device

    try:
        for sample in calib_samples:
            enc = tokenizer(
                sample["text"],
                return_tensors="pt",
                truncation=True,
                max_length=cfg.calib_seq_len,
            )
            input_ids = enc["input_ids"].to(first_dev)
            if cfg.use_critical_token_weights:
                current_token_weights["w"] = compute_critical_token_weights(
                    input_ids, tokenizer, boost=cfg.critical_token_weight
                )
            else:
                current_token_weights["w"] = None
            model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    diag_h = {k: (diag_accum[k] / max(1.0, weight_sum[k])).clamp_min(1e-8) for k in diag_accum}
    full_h = {k: (full_h_accum[k] / max(1.0, weight_sum[k])) for k in full_h_accum}
    return CalibrationStats(diag_h=diag_h, act_absmax=act_absmax, full_h=full_h)


# ---------------------------------------------------------------------------
# Sensitivity Analysis & Surgical Plan Construction (Idea 1 + Idea 2 + Bug 7/10)
# ---------------------------------------------------------------------------

def compute_layer_and_row_sensitivities(
    fp_weights: Dict[str, torch.Tensor],
    t1_weights: Dict[str, torch.Tensor],
    t2_weights: Dict[str, torch.Tensor],
    stats: CalibrationStats,
    cfg: SDTConfig,
) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
    """
    Computes normalized output-error reduction (benefit per parameter) when upgrading
    from T1 -> T2, weighted by input-channel Hessian energy d_j.
    Also boosts k_proj / v_proj to protect KV-cache coherence (Bug 10).
    Returns:
      - layer_scores: Dict[layer_name, scalar priority score]
      - row_scores  : Dict[layer_name, Tensor[out_features] priority score per row]
    """
    layer_scores: Dict[str, float] = {}
    row_scores: Dict[str, torch.Tensor] = {}

    for name, w_fp in fp_weights.items():
        d = stats.diag_h[name].to(torch.float32)  # [in_f]
        w_f = w_fp.to(torch.float32)
        w1 = t1_weights[name].to(torch.float32)
        w2 = t2_weights[name].to(torch.float32)

        # Expected squared output error per output channel: sum_j d_j * (w_ij - w_hat_ij)^2
        err1_row = ((w_f - w1).pow(2) * d.unsqueeze(0)).sum(dim=1)
        err2_row = ((w_f - w2).pow(2) * d.unsqueeze(0)).sum(dim=1)
        sig_row = (w_f.pow(2) * d.unsqueeze(0)).sum(dim=1).clamp_min(1e-8)

        # Relative error saved per row (normalized by signal power)
        gain_row = ((err1_row - err2_row).clamp_min(0.0)) / sig_row

        # KV-cache protection boost for k_proj / v_proj (Bug 10)
        low = name.lower()
        boost = cfg.kv_sensitivity_boost if ("k_proj" in low or "v_proj" in low) else 1.0
        gain_row = gain_row * boost

        row_scores[name] = gain_row.cpu()
        # Benefit per parameter = mean relative error reduction across rows
        layer_scores[name] = float(gain_row.mean().item())

    return layer_scores, row_scores


def build_surgical_plan(
    layer_shapes: Dict[str, Tuple[int, int]],
    layer_scores: Dict[str, float],
    row_scores: Dict[str, torch.Tensor],
    target_upgrade_fraction: float,
    granularity: str = "matrix",
    upgraded_kind: str = "t2",
) -> Dict[str, Dict[str, Any]]:
    """
    Builds a CPU-friendly surgical quantization plan hitting target_upgrade_fraction
    of body parameters.
      - granularity="matrix": greedy by layer priority score
      - granularity="row"   : global top-K output channels (contiguous index subset per layer)
    """
    frac = max(0.0, min(1.0, float(target_upgrade_fraction)))
    total_body_params = sum(o * i for o, i in layer_shapes.values())

    if frac <= 0.0:
        return {name: {"kind": "t1"} for name in layer_shapes}
    if frac >= 1.0:
        return {name: {"kind": upgraded_kind} for name in layer_shapes}

    if granularity == "matrix":
        target_params = frac * total_body_params
        ranked = sorted(layer_scores.items(), key=lambda kv: kv[1], reverse=True)
        plan: Dict[str, Dict[str, Any]] = {}
        acc = 0
        for name, _ in ranked:
            o, i = layer_shapes[name]
            n_p = o * i
            if acc < target_params:
                plan[name] = {"kind": upgraded_kind}
                acc += n_p
            else:
                plan[name] = {"kind": "t1"}
        return plan

    if granularity == "row":
        # Global row-level ranking weighted by per-param gain (in_f cost)
        all_rows: List[Tuple[float, str, int, int]] = []
        for name, scores in row_scores.items():
            o, i = layer_shapes[name]
            sc_list = scores.tolist()
            for r_idx, sc in enumerate(sc_list):
                all_rows.append((sc, name, r_idx, i))
        all_rows.sort(key=lambda x: x[0], reverse=True)

        target_params = frac * total_body_params
        selected_rows: Dict[str, List[int]] = {name: [] for name in layer_shapes}
        acc = 0
        for _, name, r_idx, in_f in all_rows:
            if acc >= target_params:
                break
            selected_rows[name].append(r_idx)
            acc += in_f

        plan = {}
        for name, (out_f, _) in layer_shapes.items():
            idxs = sorted(selected_rows[name])
            if len(idxs) == 0:
                plan[name] = {"kind": "t1"}
            elif len(idxs) == out_f:
                plan[name] = {"kind": upgraded_kind}
            else:
                plan[name] = {
                    "kind": "row_mixed",
                    "upgraded_kind": upgraded_kind,
                    "upgraded_rows": idxs,
                    "upgraded_row_fraction": len(idxs) / float(out_f),
                }
        return plan

    raise ValueError(f"Unsupported granularity: {granularity}")


# ---------------------------------------------------------------------------
# Vibe Bench Aligned KLD & Top-1 Flip Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_reference_logits(
    model: nn.Module,
    tokenizer: Any,
    eval_slices: Dict[str, List[str]],
    max_len: int = 512,
) -> Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]]:
    """
    Caches FP reference log-probabilities (on CPU float32) for each held-out slice.
    Returns dict[slice_name -> list of (input_ids_cpu, ref_log_probs_cpu [T-1, V])].
    """
    model.eval()
    dev = next(model.parameters()).device
    ref_cache: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {}

    for slice_name, texts in eval_slices.items():
        entries = []
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len)
            input_ids = enc["input_ids"].to(dev)
            logits = model(input_ids=input_ids, use_cache=False).logits[0, :-1, :].to(torch.float32)
            log_p = F.log_softmax(logits, dim=-1).cpu()
            entries.append((enc["input_ids"].cpu(), log_p))
        ref_cache[slice_name] = entries
    return ref_cache


@torch.no_grad()
def evaluate_kld_metrics(
    model: nn.Module,
    ref_cache: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]],
) -> Dict[str, Any]:
    """
    Evaluates Mean KLD, p95, p99, max KLD, Same-Top-P, and Top-1 Flip Rate
    per slice and overall — aligned with Vibe Bench telemetry.
    """
    model.eval()
    dev = next(model.parameters()).device

    per_slice: Dict[str, Dict[str, float]] = {}
    all_klds: List[torch.Tensor] = []
    all_top1_matches: List[torch.Tensor] = []
    all_top5_matches: List[torch.Tensor] = []

    for slice_name, entries in ref_cache.items():
        slice_klds = []
        slice_t1 = []
        slice_t5 = []

        for input_ids_cpu, ref_log_p_cpu in entries:
            input_ids = input_ids_cpu.to(dev)
            q_logits = model(input_ids=input_ids, use_cache=False).logits[0, :-1, :].to(torch.float32)
            q_log_p = F.log_softmax(q_logits, dim=-1)
            ref_log_p = ref_log_p_cpu.to(dev)
            ref_p = ref_log_p.exp()

            # KL(P_ref || Q_quant) per token
            kld_tok = (ref_p * (ref_log_p - q_log_p)).sum(dim=-1).clamp_min(0.0)
            ref_top1 = ref_log_p.argmax(dim=-1)
            q_top1 = q_log_p.argmax(dim=-1)
            q_top5 = q_log_p.topk(k=5, dim=-1).indices

            t1_match = (ref_top1 == q_top1).to(torch.float32)
            t5_match = (q_top5 == ref_top1.unsqueeze(-1)).any(dim=-1).to(torch.float32)

            slice_klds.append(kld_tok.cpu())
            slice_t1.append(t1_match.cpu())
            slice_t5.append(t5_match.cpu())

        k_cat = torch.cat(slice_klds)
        t1_cat = torch.cat(slice_t1)
        t5_cat = torch.cat(slice_t5)

        all_klds.append(k_cat)
        all_top1_matches.append(t1_cat)
        all_top5_matches.append(t5_cat)

        same_top_p = float(t1_cat.mean().item())
        per_slice[slice_name] = {
            "kld_mean": round(float(k_cat.mean().item()), 5),
            "kld_p95": round(float(torch.quantile(k_cat, 0.95).item()), 5),
            "kld_p99": round(float(torch.quantile(k_cat, 0.99).item()), 5),
            "kld_max": round(float(k_cat.max().item()), 5),
            "same_top_p": round(same_top_p, 4),
            "top1_flip_rate": round(1.0 - same_top_p, 4),
            "top5_match_rate": round(float(t5_cat.mean().item()), 4),
            "n_tokens": int(k_cat.numel()),
        }

    k_all = torch.cat(all_klds)
    t1_all = torch.cat(all_top1_matches)
    t5_all = torch.cat(all_top5_matches)
    overall_same_top_p = float(t1_all.mean().item())

    return {
        "overall": {
            "kld_mean": round(float(k_all.mean().item()), 5),
            "kld_p95": round(float(torch.quantile(k_all, 0.95).item()), 5),
            "kld_p99": round(float(torch.quantile(k_all, 0.99).item()), 5),
            "kld_max": round(float(k_all.max().item()), 5),
            "same_top_p": round(overall_same_top_p, 4),
            "top1_flip_rate": round(1.0 - overall_same_top_p, 4),
            "top5_match_rate": round(float(t5_all.mean().item()), 4),
            "vibe_bench_healthy_kld": bool(float(k_all.mean().item()) <= 0.05),
        },
        "by_slice": per_slice,
    }


@torch.no_grad()
def evaluate_generation_probes(
    model: nn.Module,
    tokenizer: Any,
    probes: Sequence[Dict[str, Any]],
    cfg: SDTConfig,
) -> Dict[str, Any]:
    """Runs greedy generation on public tool/reasoning probes and scores with collapse_diagnostics."""
    model.eval()
    dev = next(model.parameters()).device
    diag_results = []
    samples_preview = []

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    for probe in probes[: cfg.max_gen_prompts]:
        enc = tokenizer(probe["prompt"], return_tensors="pt")
        input_ids = enc["input_ids"].to(dev)
        prompt_len = input_ids.shape[1]

        out_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        gen_ids = out_ids[0, prompt_len:]
        n_gen = int(gen_ids.numel())
        finish_reason = "length" if n_gen >= cfg.max_new_tokens else "stop"
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

        inp = ItemDiagnosticInput(
            suite_id=probe["suite_id"],
            raw_text=raw_text,
            finish_reason=finish_reason,
            thinking_budget=cfg.thinking_budget,
            expect_json=bool(probe.get("expect_json", False)),
            expected_tools=probe.get("expected_tools"),
            required_fields=probe.get("required_fields"),
        )
        diag = diagnose_item(inp)
        diag_results.append(diag)
        samples_preview.append(
            {
                "id": probe["id"],
                "finish_reason": finish_reason,
                "n_gen_tokens": n_gen,
                "tags": list(diag.tags),
                "preview": raw_text[:200],
            }
        )

    summary = summarize_job_diagnostics(diag_results)
    return {"summary": summary, "samples": samples_preview}


# ---------------------------------------------------------------------------
# Weight Precomputation & In-Place Plan Application
# ---------------------------------------------------------------------------

def precompute_quantized_banks(
    fp_weights: Dict[str, torch.Tensor],
    stats: CalibrationStats,
    cfg: SDTConfig,
    compute_device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
    """
    Precomputes T1, T2, and (optionally) INT4 quantized tensors for every target layer
    once, keeping them on CPU so sweeping all Pareto ratios takes seconds.
    """
    t1_bank: Dict[str, torch.Tensor] = {}
    t2_bank: Dict[str, torch.Tensor] = {}
    int4_bank: Optional[Dict[str, torch.Tensor]] = {} if cfg.run_int4_equal_bpw_baseline else None

    total = len(fp_weights)
    t0 = time.time()

    for idx, (name, w_cpu) in enumerate(fp_weights.items(), start=1):
        w_dev = w_cpu.to(compute_device)
        d_dev = stats.diag_h[name].to(compute_device)

        # Full Hessian lives on CPU in stats.full_h; move this layer's copy
        # to the compute device (CUDA) and free it right after use so peak
        # RAM stays low (a 6144x6144 fp32 Hessian is ~151 MB per layer).
        h_dev = None
        if cfg.use_gptq_diffusion and name in stats.full_h:
            h_dev = stats.full_h[name].to(compute_device)

        gptq_kw = dict(
            group_size=cfg.group_size,
            block_size=cfg.group_size,
            damp_ratio=cfg.gptq_damp_ratio,
            use_hessian_grid=cfg.use_hessian_grid,
            n_grid=cfg.n_threshold_grid,
            use_row_bias=cfg.use_row_bias,
            mode=cfg.mode,
            ratio_min=cfg.alpha2_ratio_min,
            ratio_max=cfg.alpha2_ratio_max,
            joint_iters=cfg.joint_iters,
        )
        if h_dev is not None:
            w_t1 = gptq_block_diffuse(w_dev, h_dev, kind="t1", **gptq_kw)
            w_t2 = gptq_block_diffuse(w_dev, h_dev, kind="t2", **gptq_kw)
        else:
            w_t1, _ = quantize_single_ternary_groups(
                w_dev,
                diag_hessian=d_dev,
                group_size=cfg.group_size,
                use_hessian_grid=cfg.use_hessian_grid,
                n_grid=cfg.n_threshold_grid,
                use_row_bias=cfg.use_row_bias,
            )
            w_t2, _ = quantize_dual_ternary_groups(
                w_dev,
                diag_hessian=d_dev,
                group_size=cfg.group_size,
                mode=cfg.mode,
                use_hessian_grid=cfg.use_hessian_grid,
                n_grid=cfg.n_threshold_grid,
                use_row_bias=cfg.use_row_bias,
                ratio_min=cfg.alpha2_ratio_min,
                ratio_max=cfg.alpha2_ratio_max,
                joint_iters=cfg.joint_iters,
            )

        t1_bank[name] = w_t1.detach().cpu()
        t2_bank[name] = w_t2.detach().cpu()

        if int4_bank is not None:
            # With GPTQ on, the INT4 baseline goes through the SAME fixed
            # GPTQ diffusion so the comparison is apples-to-apples.
            if h_dev is not None:
                w_i4 = gptq_block_diffuse(w_dev, h_dev, kind="int4", **gptq_kw)
            else:
                w_i4 = quantize_int4_groups(w_dev, group_size=cfg.group_size)
            int4_bank[name] = w_i4.detach().cpu()

        if h_dev is not None:
            stats.full_h.pop(name, None)
            del h_dev
            if torch.cuda.is_available() and idx % 20 == 0:
                torch.cuda.empty_cache()

        if idx % 20 == 0 or idx == total:
            elapsed = time.time() - t0
            print(f"  [Quantize] {idx}/{total} layers done ({elapsed:.1f}s)")

    return t1_bank, t2_bank, int4_bank


@torch.no_grad()
def apply_plan_to_model(
    model: nn.Module,
    plan: Dict[str, Dict[str, Any]],
    t1_bank: Dict[str, torch.Tensor],
    upgraded_bank: Dict[str, torch.Tensor],
) -> None:
    """Loads the selected quantized weights in-place into wrapped model layers."""
    for name, spec in plan.items():
        mod = get_module_by_name(model, name)
        dev = mod.weight.device
        dtype = mod.weight.dtype
        kind = spec["kind"]

        if kind == "t1":
            mod.weight.copy_(t1_bank[name].to(device=dev, dtype=dtype))
        elif kind in ("t2", "int4"):
            mod.weight.copy_(upgraded_bank[name].to(device=dev, dtype=dtype))
        elif kind == "row_mixed":
            w_mix = t1_bank[name].clone()
            idxs = spec["upgraded_rows"]
            w_mix[idxs] = upgraded_bank[name][idxs]
            mod.weight.copy_(w_mix.to(device=dev, dtype=dtype))
        else:
            raise ValueError(f"Unknown plan kind: {kind}")


@torch.no_grad()
def rank_layers_by_delta_kld(
    model: nn.Module,
    ref_cache: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]],
    t1_bank: Dict[str, torch.Tensor],
    t2_bank: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    """
    Direct leave-one-out delta-KLD sensitivity (Bug 2):
    Starts from 100% T2, downgrades one layer at a time to T1, and measures exact delta-KLD.
    Uses only the json_tool slice for speed while directly targeting structured collapse.
    """
    fast_cache = {"json_tool": ref_cache["json_tool"]} if "json_tool" in ref_cache else ref_cache
    full_t2_plan = {k: {"kind": "t2"} for k in t2_bank}
    apply_plan_to_model(model, full_t2_plan, t1_bank, t2_bank)
    base_kld = evaluate_kld_metrics(model, fast_cache)["overall"]["kld_mean"]
    print(f"  [delta-KLD Ranking] 100% T2 baseline KLD = {base_kld:.5f} across {len(t2_bank)} layers")

    scores: Dict[str, float] = {}
    for idx, name in enumerate(t2_bank.keys(), start=1):
        mod = get_module_by_name(model, name)
        dev, dtype = mod.weight.device, mod.weight.dtype
        mod.weight.copy_(t1_bank[name].to(device=dev, dtype=dtype))
        kld_down = evaluate_kld_metrics(model, fast_cache)["overall"]["kld_mean"]
        scores[name] = max(0.0, kld_down - base_kld)
        mod.weight.copy_(t2_bank[name].to(device=dev, dtype=dtype))
        if idx % 20 == 0 or idx == len(t2_bank):
            print(f"  [delta-KLD Ranking] {idx}/{len(t2_bank)} layers probed")
    return scores


# ---------------------------------------------------------------------------
# Report Generation & Go/No-Go Verdict
# ---------------------------------------------------------------------------

def render_markdown_report(report: Dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        f"# SDT Phase-1 Validation Report — `{cfg['model_id']}`",
        "",
        f"- **Mode:** `{cfg['mode']}` | **Granularity:** `{cfg['granularity']}` | **Activations:** `{cfg['act_quant']}` | **Group Size:** `{cfg['group_size']}`",
        f"- **Upgrades:** Hessian-Grid=`{cfg['use_hessian_grid']}`, SwiGLU-Smooth=`{cfg['use_swiglu_smooth']}`, GPTQ=`{cfg['use_gptq_diffusion']}`, Row-Bias=`{cfg['use_row_bias']}`, Critical-Tokens=`{cfg['use_critical_token_weights']}`",
        f"- **External `collapse_diagnostics.py`:** `{report['has_external_collapse_diagnostics']}`",
        "",
        "## Pareto Sweep Results",
        "",
        "| Run | Body BPW | Total BPW | Est MB | KLD (All) | KLD (JSON) | KLD p99 | Same Top-P | Schema Break | Burnout | Rep Loop |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for run in report["runs"]:
        bpw = run["bpw"]
        ko = run["kld"]["overall"]
        kj = run["kld"]["by_slice"].get("json_tool", {}).get("kld_mean", float("nan"))
        gen = run.get("generation", {}).get("summary", {}).get("tag_rates", {})
        sb = f"{gen.get('schema_break', 0.0)*100:.0f}%" if gen else "n/a"
        tb = f"{gen.get('thinking_burnout', 0.0)*100:.0f}%" if gen else "n/a"
        rl = f"{gen.get('repetition_loop', 0.0)*100:.0f}%" if gen else "n/a"
        lines.append(
            f"| `{run['label']}` | {bpw['body_bpw']:.3f} | {bpw['total_bpw']:.3f} | {bpw['est_size_mb']:.0f} | "
            f"{ko['kld_mean']:.5f} | {kj:.5f} | {ko['kld_p99']:.5f} | {ko['same_top_p']:.4f} | {sb} | {tb} | {rl} |"
        )

    lines.extend(["", "## Top 15 Most Sensitive Layers (Surgical Priority)", ""])
    for rank, (name, sc) in enumerate(report["top_sensitive_layers"][:15], start=1):
        lines.append(f"{rank}. `{name}` — score `{sc:.6f}`")

    lines.extend(["", "## Automated Go / No-Go Verdict", "", f"**{report['verdict']['status']}**: {report['verdict']['reason']}", ""])
    return "\n".join(lines)


def compute_verdict(runs: List[Dict[str, Any]]) -> Dict[str, str]:
    sdt_runs = [r for r in runs if r["family"] == "sdt"]
    healthy_low = [
        r for r in sdt_runs
        if r["bpw"]["upgraded_body_fraction"] <= 0.36 and r["kld"]["overall"]["kld_mean"] <= 0.05
    ]
    if healthy_low:
        best = min(healthy_low, key=lambda r: r["bpw"]["body_bpw"])
        return {
            "status": "GO (Strong Validation)",
            "reason": (
                f"{best['label']} achieved healthy KLD ({best['kld']['overall']['kld_mean']:.5f} <= 0.05) "
                f"at {best['bpw']['body_bpw']:.3f} body BPW."
            ),
        }

    full_t2 = [r for r in sdt_runs if r["bpw"]["upgraded_body_fraction"] >= 0.99]
    if full_t2 and full_t2[0]["kld"]["overall"]["kld_mean"] <= 0.08:
        return {
            "status": "ITERATE (Partial Signal)",
            "reason": (
                f"100% T2 reached KLD {full_t2[0]['kld']['overall']['kld_mean']:.5f}, but <=35% surgery "
                "exceeded 0.05 KLD. Next step: enable --use-gptq-diffusion, --granularity row, or light block scale refinement."
            ),
        }

    return {
        "status": "STOP / RETHINK PTQ",
        "reason": (
            "Even high-ratio Dual-Ternary exceeded 0.08 KLD under pure PTQ. "
            "Check --act-quant fp16 ablation to isolate INT8 activation sensitivity vs weight error."
        ),
    }


# ---------------------------------------------------------------------------
# Main Experiment Orchestrator
# ---------------------------------------------------------------------------

def run_experiment(cfg: SDTConfig) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)

    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    torch_dtype = dtype_map[cfg.dtype]

    print(f"[1/7] Loading {cfg.model_id} (dtype={cfg.dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        torch_dtype=torch_dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.eval()
    compute_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    total_model_params = sum(p.numel() for p in model.parameters())
    target_layers = discover_target_linear_layers(model)
    layer_shapes = {k: (m.out_features, m.in_features) for k, m in target_layers.items()}
    print(f"      Total params: {total_model_params/1e6:.1f}M | Target body nn.Linear layers: {len(target_layers)}")

    calib_samples = build_public_calibration_samples()
    eval_slices = build_public_eval_kld_slices()
    gen_probes = build_generation_probes()

    print("[2/7] Caching FP reference logits on held-out slices...")
    ref_cache = collect_reference_logits(model, tokenizer, eval_slices, max_len=cfg.eval_seq_len)

    fp_gen_result = None
    if cfg.run_generation_probes:
        print("      Running FP reference generation probes...")
        fp_gen_result = evaluate_generation_probes(model, tokenizer, gen_probes, cfg)

    print("[3/7] Running critical-token-weighted calibration pass...")
    stats = collect_calibration_stats(model, tokenizer, target_layers, calib_samples, cfg)

    if cfg.use_swiglu_smooth:
        n_smooth = apply_swiglu_smoothing(model, stats.act_absmax, alpha=cfg.swiglu_smooth_alpha)
        print(f"      Applied zero-overhead SwiGLU smoothing to {n_smooth} MLP blocks.")
        # Re-collect stats after smoothing so Hessian reflects smoothed down_proj inputs
        stats = collect_calibration_stats(model, tokenizer, target_layers, calib_samples, cfg)

    # Snapshot FP weights to CPU before wrapping
    fp_weights = {name: mod.weight.detach().cpu().clone() for name, mod in target_layers.items()}

    # Wrap target linear layers for simulated INT8 activation quantization (Bug 9)
    for name, mod in target_layers.items():
        wrapper = QuantizedLinearWrapper(mod, act_quant=cfg.act_quant).to(mod.weight.device)
        set_module_by_name(model, name, wrapper)

    print("[4/7] Precomputing T1, T2, and Equal-BPW INT4 weight banks...")
    t1_bank, t2_bank, int4_bank = precompute_quantized_banks(fp_weights, stats, cfg, compute_device)

    print(f"[5/7] Computing surgical sensitivity ranking ({cfg.sensitivity_method})...")
    layer_scores, row_scores = compute_layer_and_row_sensitivities(fp_weights, t1_bank, t2_bank, stats, cfg)
    if cfg.sensitivity_method == "delta_kld":
        layer_scores = rank_layers_by_delta_kld(model, ref_cache, t1_bank, t2_bank)

    ranked_layers = sorted(layer_scores.items(), key=lambda kv: kv[1], reverse=True)
    print("      Top 5 most sensitive layers:")
    for nm, sc in ranked_layers[:5]:
        print(f"        - {nm}: {sc:.6f}")

    # Free fp_weights & full_h to keep RAM comfortable on Kaggle
    del fp_weights
    stats.full_h.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[6/7] Executing Pareto sweep (SDT + Equal-BPW T1+INT4 competitor)...")
    runs: List[Dict[str, Any]] = []

    for ratio in cfg.t2_ratios:
        label = f"SDT_{cfg.granularity}_{int(round(ratio * 100)):03d}pct_T2"
        plan = build_surgical_plan(
            layer_shapes,
            layer_scores,
            row_scores,
            target_upgrade_fraction=ratio,
            granularity=cfg.granularity,
            upgraded_kind="t2",
        )
        bpw = compute_bpw_metrics(
            total_model_params,
            layer_shapes,
            plan,
            group_size=cfg.group_size,
            use_row_bias=cfg.use_row_bias,
            embed_bpw=cfg.embed_bpw_assumption,
        )
        apply_plan_to_model(model, plan, t1_bank, t2_bank)
        kld_res = evaluate_kld_metrics(model, ref_cache)

        entry: Dict[str, Any] = {
            "label": label,
            "family": "sdt",
            "target_ratio": ratio,
            "bpw": bpw,
            "kld": kld_res,
        }
        if cfg.run_generation_probes:
            entry["generation"] = evaluate_generation_probes(model, tokenizer, gen_probes, cfg)

        runs.append(entry)
        print(
            f"      {label:28s} | body={bpw['body_bpw']:.3f} bpw | "
            f"KLD={kld_res['overall']['kld_mean']:.5f} (JSON={kld_res['by_slice']['json_tool']['kld_mean']:.5f}) | "
            f"same_top_p={kld_res['overall']['same_top_p']:.4f}"
        )

        # Equal-BPW competitor baseline (Bug 5): match SDT's exact body_bpw using T1 + INT4
        if cfg.run_int4_equal_bpw_baseline and int4_bank is not None and 0.0 < ratio < 1.0:
            # Since INT4 adds ~(4.25 - 1.725)=2.525 bpw vs T2 adding ~(3.45 - 1.725)=1.725 bpw,
            # scale INT4 upgraded fraction by (delta_t2 / delta_int4) for fair Equal-BPW comparison.
            scale_oh = 16.0 / float(cfg.group_size)
            delta_t2 = 1.60 + scale_oh
            delta_int4 = (4.0 + 2.0 * scale_oh) - (1.60 + scale_oh)
            eq_int4_ratio = min(1.0, ratio * (delta_t2 / delta_int4))

            i4_label = f"BASE_T1_INT4_eq_{int(round(ratio * 100)):03d}pct"
            i4_plan = build_surgical_plan(
                layer_shapes,
                layer_scores,
                row_scores,
                target_upgrade_fraction=eq_int4_ratio,
                granularity=cfg.granularity,
                upgraded_kind="int4",
            )
            i4_bpw = compute_bpw_metrics(
                total_model_params,
                layer_shapes,
                i4_plan,
                group_size=cfg.group_size,
                use_row_bias=cfg.use_row_bias,
                embed_bpw=cfg.embed_bpw_assumption,
            )
            apply_plan_to_model(model, i4_plan, t1_bank, int4_bank)
            i4_kld = evaluate_kld_metrics(model, ref_cache)

            i4_entry: Dict[str, Any] = {
                "label": i4_label,
                "family": "baseline_t1_int4",
                "matched_sdt_ratio": ratio,
                "int4_ratio": round(eq_int4_ratio, 4),
                "bpw": i4_bpw,
                "kld": i4_kld,
            }
            if cfg.run_generation_probes:
                i4_entry["generation"] = evaluate_generation_probes(model, tokenizer, gen_probes, cfg)

            runs.append(i4_entry)
            print(
                f"      {i4_label:28s} | body={i4_bpw['body_bpw']:.3f} bpw | "
                f"KLD={i4_kld['overall']['kld_mean']:.5f} (JSON={i4_kld['by_slice']['json_tool']['kld_mean']:.5f}) | "
                f"same_top_p={i4_kld['overall']['same_top_p']:.4f}"
            )

    print("[7/7] Saving portable JSON + Markdown report...")
    verdict = compute_verdict(runs)
    report = {
        "schema_version": "sdt_phase1_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "has_external_collapse_diagnostics": HAS_EXTERNAL_COLLAPSE_DIAG,
        "config": asdict(cfg),
        "fp_reference_generation": fp_gen_result,
        "top_sensitive_layers": [[k, round(v, 6)] for k, v in ranked_layers[:30]],
        "runs": runs,
        "verdict": verdict,
    }

    json_path = Path(cfg.output_dir) / "sdt_experiment_results.json"
    md_path = Path(cfg.output_dir) / "sdt_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    print(f"\nDone! Verdict: {verdict['status']} — {verdict['reason']}")
    print(f"Saved: {json_path} and {md_path}")
    return report


# ---------------------------------------------------------------------------
# Built-in Self-Test (CPU, No Model Download Required)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    """Verifies core math, SwiGLU invariance, GPTQ diffusion, row/matrix surgery, and quarantine guard."""
    torch.manual_seed(0)

    # 1. Quarantine guard must fail closed on private Vibe Bench suites
    try:
        assert_public_calibration_records([{"suite": "tool_schema_torture", "text": "test"}])
        raise AssertionError("Quarantine guard failed to block private suite!")
    except RuntimeError:
        pass

    # 2. Dual-Ternary beats Single-Ternary in weighted MSE & respects ratio clamp
    W = torch.randn(64, 256)
    d = torch.linspace(0.5, 5.0, 256)
    w1, _ = quantize_single_ternary_groups(W, diag_hessian=d, group_size=128)
    w2, meta2 = quantize_dual_ternary_groups(W, diag_hessian=d, group_size=128, mode="joint")
    err1 = ((W - w1).pow(2) * d).mean().item()
    err2 = ((W - w2).pow(2) * d).mean().item()
    assert err2 < err1 * 0.5, f"Expected Dual-Ternary MSE << Single-Ternary ({err2:.4f} vs {err1:.4f})"
    assert 0.249 <= meta2["ratio_mean"] <= 0.441, f"Ratio out of bounds: {meta2['ratio_mean']}"

    # 3. Elastic mode also reduces error cleanly
    w2_el, _ = quantize_dual_ternary_groups(W, diag_hessian=d, group_size=128, mode="elastic")
    err2_el = ((W - w2_el).pow(2) * d).mean().item()
    assert err2_el < err1 * 0.65, f"Elastic Dual-Ternary failed to improve ({err2_el:.4f} vs {err1:.4f})"

    # 4. SwiGLU smoothing exact mathematical invariance
    class _ToySwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(64, 128, bias=False)
            self.up_proj = nn.Linear(64, 128, bias=False)
            self.down_proj = nn.Linear(128, 64, bias=False)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    mlp = _ToySwiGLU()
    x = torch.randn(4, 16, 64)
    y_before = mlp(x)
    act_max = torch.linspace(1.0, 25.0, 128)
    n_sm = apply_swiglu_smoothing(mlp, {"down_proj": act_max}, alpha=0.5)
    assert n_sm == 1
    y_after = mlp(x)
    max_diff = (y_before - y_after).abs().max().item()
    assert max_diff < 1e-4, f"SwiGLU smoothing broke invariance: max_diff={max_diff}"

    # 5. GPTQ diffusion with FIXED per-group grids: strict discreteness.
    #    The old per-column refit made quant_fn the identity on [O, 1]
    #    columns (Run 2C fake KLD 0.030); the fixed version must return
    #    at most 3 / 9 / 16 unique values per group (after row_bias).
    X = torch.randn(128, 128)
    H = (X.T @ X) / 128.0
    W_sq = torch.randn(64, 128)
    d_sq = torch.diag(H).clamp_min(1e-8)
    beta_sq = (W_sq * d_sq.unsqueeze(0)).sum(dim=1, keepdim=True) / d_sq.sum().clamp_min(1e-8)
    for kind, max_u in (("t1", 3), ("t2", 9), ("int4", 16)):
        W_gptq = gptq_block_diffuse(W_sq, H, kind=kind, group_size=64, block_size=64)
        assert W_gptq.shape == W_sq.shape, f"GPTQ {kind} shape mismatch"
        assert torch.isfinite(W_gptq).all(), f"GPTQ {kind} has NaN/Inf"
        uniq = _max_unique_per_group(W_gptq - beta_sq, group_size=64)
        assert uniq <= max_u, f"GPTQ {kind} discreteness violated: {uniq} unique > {max_u}"
    # ... and it must actually quantize (rel_l2 clearly above zero, unlike
    # the old identity bug where rel_l2 was ~0.00).
    W_gptq_t1 = gptq_block_diffuse(W_sq, H, kind="t1", group_size=64, block_size=64)
    rel = float((W_sq - W_gptq_t1).norm().item() / max(W_sq.norm().item(), 1e-8))
    assert rel > 0.1, f"GPTQ T1 looks like the identity again (rel_l2={rel:.4f})"

    # 6. Row-wise surgical plan & realistic BPW accounting
    shapes = {"l0": (64, 128), "l1": (64, 128)}
    l_scores = {"l0": 0.8, "l1": 0.2}
    r_scores = {"l0": torch.linspace(0.5, 1.0, 64), "l1": torch.linspace(0.0, 0.4, 64)}
    plan = build_surgical_plan(shapes, l_scores, r_scores, target_upgrade_fraction=0.25, granularity="row")
    bpw = compute_bpw_metrics(20000, shapes, plan, group_size=128)
    assert 0.20 <= bpw["upgraded_body_fraction"] <= 0.30
    assert 1.8 < bpw["body_bpw"] < 2.6

    print("ALL SDT SELF-TESTS PASSED SUCCESSFULLY.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ChukarAI Surgical Dual-Ternary (SDT) Phase-1 Kaggle Pipeline")
    p.add_argument("--self-test", action="store_true", help="Run fast CPU math & invariant unit tests and exit")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B", help="HF model ID (e.g. Qwen/Qwen3-1.7B or LiquidAI/LFM3-1.7B)")
    p.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--mode", default="joint", choices=["joint", "elastic"])
    p.add_argument("--granularity", default="matrix", choices=["matrix", "row"])
    p.add_argument("--act-quant", default="int8_per_token", choices=["int8_per_token", "fp16"])
    p.add_argument("--sensitivity-method", default="weighted_l2_kv", choices=["weighted_l2_kv", "delta_kld"])
    p.add_argument("--t2-ratios", default="0.0,0.15,0.25,0.35,0.50,0.75,1.0", help="Comma-separated T2 fractions")
    p.add_argument("--no-hessian-grid", action="store_true")
    p.add_argument("--no-swiglu-smooth", action="store_true")
    p.add_argument("--use-gptq-diffusion", action="store_true")
    p.add_argument("--no-row-bias", action="store_true")
    p.add_argument("--no-critical-weights", action="store_true")
    p.add_argument("--no-int4-baseline", action="store_true")
    p.add_argument("--no-gen-probes", action="store_true")
    p.add_argument("--max-gen-prompts", type=int, default=6)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--output-dir", default="sdt_outputs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    ratios = tuple(float(x.strip()) for x in args.t2_ratios.split(",") if x.strip())
    cfg = SDTConfig(
        model_id=args.model,
        dtype=args.dtype,
        group_size=args.group_size,
        mode=args.mode,
        granularity=args.granularity,
        act_quant=args.act_quant,
        use_hessian_grid=not args.no_hessian_grid,
        use_swiglu_smooth=not args.no_swiglu_smooth,
        use_gptq_diffusion=args.use_gptq_diffusion,
        use_row_bias=not args.no_row_bias,
        use_critical_token_weights=not args.no_critical_weights,
        sensitivity_method=args.sensitivity_method,
        t2_ratios=ratios,
        run_int4_equal_bpw_baseline=not args.no_int4_baseline,
        run_generation_probes=not args.no_gen_probes,
        max_gen_prompts=args.max_gen_prompts,
        max_new_tokens=args.max_new_tokens,
        output_dir=args.output_dir,
    )
    run_experiment(cfg)


if __name__ == "__main__":
    main()
