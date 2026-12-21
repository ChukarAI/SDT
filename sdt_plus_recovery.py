#!/usr/bin/env python3
"""
SDT+ Lightweight Recovery — Qwen/Qwen3-1.7B (2xT4).

Phase-1 pure PTQ is concluded (Run 2C-Fixed: 50% T2 KLD 2.433, 75% T2
KLD 0.651, 100% T2 KLD 0.358 — clean PTQ ceiling, still far from the
healthy Vibe Bench regime KLD <= 0.05-0.10). This script recovers the
two target operating points 50% T2 (~2.60 bpw) and 75% T2 (~3.03 bpw)
starting from the EXACT Matrix + delta_kld + Fixed GPTQ
selection/initialization, WITHOUT modifying sdt_kaggle_experiment.py.

Two stages, both with int8_per_token activation fake-quant active
(W1.58A8 / W3.16A8):

  Stage A — Ultra-light, frozen discrete codes, end-to-end forward KL.
    Only per-group alpha1/alpha2 (ratio clamped 0.25-0.44), row_bias
    and RMSNorm weights are trained (fp32 where the module owns them).
    FP16 teacher on cuda:1, student on cuda:0 (+ grad checkpointing).

  Stage B — Block-wise STE code+scale recovery, then E2E Stage A polish.
    One transformer block at a time in fp32 on cuda:0 (< 2 GB VRAM):
    latent weights (STE-snapped to the exact per-128-group 3/9-level
    grid) + alpha1/alpha2 + row_bias + block RMSNorm, MSE against the
    FP16 teacher block output while feeding the student's own quantized
    prefix hidden states (X_q), so each block cancels cumulative
    upstream error. Codes are hard-snapped & frozen before the next
    block. Ends with a short E2E Stage A KL polish (~100 steps).

Guardrails (same as Phase-1):
  * Strictly isolated from Vibe Bench / D1 / R2. Outputs are portable
    JSON + Markdown under sdt_outputs/.
  * Quarantine, fail-closed: NO Vibe Bench private suite is ever used
    for calibration/tuning (assert_public_calibration_records + the
    recovery-corpus overlap assertion below).
  * Recovery corpus is public only (Salesforce/wikitext-2 + allenai/c4
    streaming + NousResearch/hermes-function-calling-v1 + python-code
    instructions, glaive-fc extra, clean built-in fallback <20%) and
    asserts ZERO exact text overlap with the held-out KLD eval slices
    AND the generation probes.
  * Strict discreteness invariant is audited before ANY eval number is
    reported: max_unique_per_group(Q - row_bias) <= 3 (T1) / <= 9 (T2),
    frac == 1.0, zero NaN/Inf.
  * No blind retry on OOM/NaN: exact traceback + metrics are reported.

Usage (Kaggle 2xT4):
  python3 sdt_plus_recovery.py --self-test        # fast CPU checks
  PYTHONUNBUFFERED=1 python3 sdt_plus_recovery.py \
      --model Qwen/Qwen3-1.7B --t2-ratios 0.50,0.75 \
      --output-dir sdt_outputs/sdt_plus_recovery

v3 changes (2026-12-09; sdt_kaggle_experiment.py untouched):
  1. Multislice calibration ranking (default --ranking multislice):
     the surgical plan is no longer chosen by exact delta-KLD on the
     json_tool HELD-OUT eval slice alone (that ranked on the very slice
     later reported). rank_layers_by_delta_kld_multislice scores each
     layer by a blended KLD (0.5 json_tool + 0.25 general + 0.25
     long_ctx) on a calibration cache built from the public inline
     calibration records + small streamed sets from the recovery-corpus
     sources. --ranking json reproduces the old behavior exactly.
  2. Stage B block loss is critical-token-weighted MSE (same
     compute_critical_token_weights, boost=cfg.kl_boost, renormalized
     to mean weight 1.0 per batch). Capture/STE/hard_snap/checkpoints
     unchanged.
  3. Two new generation probes: tool_multiturn (3-turn tool-use
     conversation) and stop_discipline (one-word answer, must stop).
     Teacher gate is now 0/8 total — the original 6 at 0/6 PLUS these
     2 at 0/2; the original 0/6 gate is NOT redefined.
  4. Marginal-gain ranking curve (measurement only): cumulative
     delta-KLD vs upgraded-body-fraction + elbow fractions, logged and
     stored under "ranking_curve" in sdt_plus_results.json.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import random
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Verified Phase-1 code, imported unmodified ---------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sdt_kaggle_experiment import (  # noqa: E402
    HAS_EXTERNAL_COLLAPSE_DIAG,
    SDTConfig,
    QuantizedLinearWrapper,
    apply_plan_to_model,
    assert_public_calibration_records,
    build_generation_probes,
    build_public_calibration_samples,
    build_public_eval_kld_slices,
    build_surgical_plan,
    collect_calibration_stats,
    collect_reference_logits,
    compute_bpw_metrics,
    compute_critical_token_weights,
    compute_layer_and_row_sensitivities,
    discover_target_linear_layers,
    evaluate_kld_metrics,
    get_module_by_name,
    gptq_block_diffuse,
    _fit_block_grid,
    quantize_dual_ternary_groups,
    quantize_single_ternary_groups,
    rank_layers_by_delta_kld,
    set_module_by_name,
    _max_unique_per_group,
)

try:
    from collapse_diagnostics import (  # noqa: E402
        ItemDiagnosticInput,
        diagnose_item,
        summarize_job_diagnostics,
    )
except Exception:  # pragma: no cover - fallback to the experiment module's copy
    from sdt_kaggle_experiment import (  # noqa: E402
        ItemDiagnosticInput,
        diagnose_item,
        summarize_job_diagnostics,
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class PlusConfig:
    model_id: str = "Qwen/Qwen3-1.7B"
    dtype: str = "fp16"
    group_size: int = 128
    mode: str = "joint"
    granularity: str = "matrix"
    act_quant: str = "int8_per_token"
    alpha2_ratio_min: float = 0.25
    alpha2_ratio_max: float = 0.44
    joint_iters: int = 3
    use_hessian_grid: bool = True
    n_threshold_grid: int = 16
    use_row_bias: bool = True
    use_gptq_diffusion: bool = True
    gptq_damp_ratio: float = 0.01
    sensitivity_method: str = "delta_kld"
    kv_sensitivity_boost: float = 2.0
    # v3: "multislice" (blended-KLD ranking on a calibration cache) or
    # "json" (old behavior: rank on the json_tool held-out eval slice).
    ranking: str = "multislice"
    seed: int = 42

    # Recovery corpus
    n_corpus: int = 192
    seq_len: int = 512

    # Operating points
    t2_ratios: Tuple[float, ...] = (0.50, 0.75)

    # Stage A (frozen codes, E2E forward KL)
    steps_a: int = 200
    steps_polish: int = 100
    lr_scales: float = 2e-3
    lr_norms: float = 5e-3
    batch_a: int = 4
    kl_boost: float = 6.0  # critical-token loss weight (spec: 4x-8x)

    # Stage B (block-wise STE)
    steps_per_block: int = 120
    lr_block: float = 1e-3
    batch_block: int = 4
    capture_seqs: int = 24  # distinct recovery sequences captured per block

    # Eval / generation
    max_new_tokens: int = 384  # strict JSON/tool probes (thinking OFF)
    max_new_tokens_reasoning: int = 768  # reasoning/code probes (Fix 2)
    thinking_budget: int = 256

    stages: str = "both"  # "a" | "b" | "both"
    output_dir: str = "sdt_outputs/sdt_plus_recovery"


def peak_mem_gib() -> Dict[str, float]:
    """Peak CPU RAM (cgroup) + peak GPU VRAM on every visible device."""
    out: Dict[str, float] = {}
    for path in (
        "/sys/fs/cgroup/memory.peak",
        "/sys/fs/cgroup/memory/memory.max_usage_in_bytes",
    ):
        try:
            out["cpu_peak_gib"] = round(int(Path(path).read_text().strip()) / (1024 ** 3), 2)
            break
        except Exception:
            continue
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            out[f"cuda{i}_peak_gib"] = round(
                torch.cuda.max_memory_allocated(i) / (1024 ** 3), 2
            )
    return out


# ---------------------------------------------------------------------------
# Discrete-grid helpers (exact per-128-group 3/9-level grids)
# ---------------------------------------------------------------------------

_PAIR_T1 = torch.tensor([-1.0, 0.0, 1.0])
_PAIRS_T2_S1 = torch.tensor([-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
_PAIRS_T2_S2 = torch.tensor([-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0])


def _group_view(w: torch.Tensor, group_size: int) -> Tuple[torch.Tensor, int, int]:
    """w [O, I] -> [O, G, g] with zero padding; returns (wg, in_f, n_groups)."""
    out_f, in_f = w.shape
    pad = (group_size - in_f % group_size) % group_size
    if pad:
        w = F.pad(w, (0, pad), value=0.0)
    return w.view(out_f, -1, group_size), in_f, w.shape[1] // group_size


def snap_codes(
    w_centered: torch.Tensor,
    alpha1: torch.Tensor,
    alpha2: Optional[torch.Tensor],
    kind: str,
    group_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Nearest-level assignment of centered weights to the FIXED per-group
    grid. alpha1/alpha2 are [O, G] fp32. Returns (code1, code2) int8
    [O, I] (code2 is all zeros for kind == "t1").
    """
    wg, in_f, _ = _group_view(w_centered.to(torch.float32), group_size)
    a1 = alpha1.to(torch.float32).unsqueeze(-1).clamp_min(1e-8)  # [O, G, 1]
    if kind == "t1":
        c1 = torch.clamp(torch.round(wg / a1), -1.0, 1.0).to(torch.int8)
        c2 = torch.zeros_like(c1)
    elif kind == "t2":
        a2 = alpha2.to(torch.float32).unsqueeze(-1).clamp_min(0.0)  # [O, G, 1]
        dev = wg.device
        s1 = _PAIRS_T2_S1.to(dev)
        s2 = _PAIRS_T2_S2.to(dev)
        levels = a1 * s1.view(1, 1, 9) + a2 * s2.view(1, 1, 9)  # [O, G, 9]
        idx = (wg.unsqueeze(-1) - levels.unsqueeze(-2)).abs().argmin(dim=-1)
        c1 = s1[idx].to(torch.int8)
        c2 = s2[idx].to(torch.int8)
    else:
        raise ValueError(f"Unknown kind: {kind}")
    return c1.view(c1.shape[0], -1)[:, :in_f].contiguous(), c2.view(c2.shape[0], -1)[:, :in_f].contiguous()


def reconstruct_from_codes(
    code1: torch.Tensor,
    code2: torch.Tensor,
    alpha1: torch.Tensor,
    alpha2: Optional[torch.Tensor],
    row_bias: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Q = code1*alpha1 + code2*alpha2 + row_bias (fp32 [O, I])."""
    out_f, in_f = code1.shape
    a1 = alpha1.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :in_f]
    q = code1.to(torch.float32) * a1
    if alpha2 is not None:
        a2 = alpha2.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :in_f]
        q = q + code2.to(torch.float32) * a2
    return q + row_bias.to(torch.float32)


def _plain_quantize_codes(
    w: torch.Tensor,
    diag_h: torch.Tensor,
    kind: str,
    group_size: int = 128,
    use_hessian_grid: bool = True,
    n_grid: int = 16,
    use_row_bias: bool = True,
    mode: str = "joint",
    ratio_min: float = 0.25,
    ratio_max: float = 0.44,
    joint_iters: int = 3,
) -> Dict[str, torch.Tensor]:
    """
    Plain (non-diffused) quantization returning the EXACT discrete
    codes + scales. Codes come from the verified quantizers' own
    output — never from a refit of the dequantized tensor:
      T1: meta["t1"] already holds the int8 codes.
      T2: snapping the quantizer's own w_hat with its own fitted
          alphas reproduces its codes (verified: 0 mismatches).
    The stored q is the reconstruction from the returned codes, so
    the entry is self-consistent by construction.
    """
    w32 = w.detach().to(torch.float32)
    d = diag_h.detach().to(device=w.device, dtype=torch.float32)
    out_f, in_f = w32.shape
    if kind == "t1":
        w_hat, meta = quantize_single_ternary_groups(
            w32, diag_hessian=d, group_size=group_size,
            use_hessian_grid=use_hessian_grid, n_grid=n_grid,
            use_row_bias=use_row_bias,
        )
        c1 = meta["t1"].reshape(out_f, -1)[:, :in_f].to(torch.int8).contiguous()
        c2 = torch.zeros_like(c1)
        a1 = meta["alpha1"].to(torch.float32)
        a2 = None
        beta = meta["beta"].to(torch.float32).view(-1, 1)
    elif kind == "t2":
        w_hat, meta = quantize_dual_ternary_groups(
            w32, diag_hessian=d, group_size=group_size, mode=mode,
            use_hessian_grid=use_hessian_grid, n_grid=n_grid,
            use_row_bias=use_row_bias, ratio_min=ratio_min,
            ratio_max=ratio_max, joint_iters=joint_iters,
        )
        a1 = meta["alpha1"].to(torch.float32)
        a2 = meta["alpha2"].to(torch.float32)
        beta = meta["beta"].to(torch.float32).view(-1, 1)
        c1, c2 = snap_codes(w_hat.to(torch.float32) - beta, a1, a2, "t2", group_size)
    else:
        raise ValueError(f"_plain_quantize_codes: kind {kind} not supported")
    q = reconstruct_from_codes(c1, c2, a1, a2, beta, group_size)
    return {"code1": c1, "code2": c2, "alpha1": a1, "alpha2": a2,
            "row_bias": beta,
            "dead_mask": torch.zeros(in_f, dtype=torch.bool, device=w.device),
            "q": q}


def gptq_block_codes(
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
) -> Dict[str, torch.Tensor]:
    """
    EXACT mirror of the verified gptq_block_diffuse (same math, same
    order of operations, same frozen per-group grid) — but it returns
    the discrete codes and scales DIRECTLY instead of only the
    dequantized Q:

      code1/code2 : int8 [O, I]  (code2 is zeros for T1)
      alpha1      : fp32 [O, G]
      alpha2      : fp32 [O, G] (None for T1)
      row_bias    : fp32 [O, 1]
      dead_mask   : bool [I]     (input channels with diag_h <= 0)
      q           : fp32 [O, I]  (the dequantized tensor, for checks)

    This replaces decompose_to_codes (REMOVED): reverse-engineering
    codes from an already-dequantized FP16 Q fails whenever a
    128-group does not populate all 9 levels or has FP16/beta drift
    (the v1 Kaggle crash: recon error 6.33e-02 at 11.1 min). The
    codes recorded here are the ones the GPTQ loop itself snapped, so
    reconstruct_from_codes(codes, alphas, beta) == Q to ~1e-7 on
    every live column (asserted below, tolerance 1e-4 for fp16
    casting).

    Dead columns (diag_h <= 0): the original GPTQ forces Q[:, dead]
    = 0.0 while the codes would reconstruct beta there. Their codes
    are stored as 0 and the mask is carried into SDTPlusLinear, whose
    weight_matrix() zeroes those columns. The channel never activates
    (diag_h == 0), so Q == 0 and Q == beta are functionally identical
    — but the stored mask keeps the discreteness audit exact.
    """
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

    d_raw = diag_h.to(device=device, dtype=torch.float32).clamp_min(1e-8)
    if use_row_bias:
        beta = (W0 * d_raw.unsqueeze(0)).sum(dim=1, keepdim=True) / d_raw.sum().clamp_min(1e-8)
    else:
        beta = torch.zeros((out_f, 1), device=device, dtype=torch.float32)
    W = (W0 - beta).clone()

    damp = damp_ratio * torch.mean(torch.diag(H)).clamp_min(1e-6)
    H.diagonal().add_(damp)

    def _plain_fallback_codes() -> Dict[str, torch.Tensor]:
        return _plain_quantize_codes(
            W0, torch.diag(H), kind, group_size, use_hessian_grid,
            n_grid, use_row_bias, mode, ratio_min, ratio_max, joint_iters)

    try:
        L = torch.linalg.cholesky(H)
        H_inv = torch.cholesky_inverse(L)
        H_inv_chol = torch.linalg.cholesky(H_inv, upper=True)
    except RuntimeError:
        return _plain_fallback_codes()

    Q = torch.zeros_like(W)
    C1 = torch.zeros(out_f, in_f, dtype=torch.int8, device=device)
    C2 = torch.zeros(out_f, in_f, dtype=torch.int8, device=device)
    n_groups = (in_f + group_size - 1) // group_size
    A1 = torch.zeros(out_f, n_groups, dtype=torch.float32, device=device)
    A2 = torch.zeros(out_f, n_groups, dtype=torch.float32, device=device)
    rows = torch.arange(out_f, device=device)
    s1_t2 = _PAIRS_T2_S1.to(device)
    s2_t2 = _PAIRS_T2_S2.to(device)

    for c0 in range(0, in_f, block_size):
        c1 = min(c0 + block_size, in_f)
        G = c1 - c0
        bi = c0 // block_size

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
        # Recover the block's (alpha1, alpha2) from the frozen levels:
        #   T1: levels = [-a1, 0, +a1]            -> a1 = levels[:, 2]
        #   T2: levels[8] = a1+a2, levels[6] = a1-a2 (pair order
        #       (-1,-1)..(1,1) matches _PAIRS_T2_S1/_PAIRS_T2_S2)
        #       -> a1 = (L8+L6)/2, a2 = (L8-L6)/2 (exact to ~1e-7).
        if kind == "t1":
            A1[:, bi] = levels[:, 2]
        elif kind == "t2":
            A1[:, bi] = (levels[:, 8] + levels[:, 6]) / 2.0
            A2[:, bi] = (levels[:, 8] - levels[:, 6]) / 2.0
        else:
            raise ValueError(f"gptq_block_codes: unknown kind {kind}")

        # Step B: snap each column to the FROZEN grid, diffuse error onward.
        for j in range(G):
            w_col = Wb[:, j]
            idx = (w_col.unsqueeze(1) - levels).abs().argmin(dim=1)
            q_col = levels[rows, idx]
            Qb[:, j] = q_col
            if kind == "t1":
                C1[:, c0 + j] = (idx - 1).to(torch.int8)
            else:
                C1[:, c0 + j] = s1_t2[idx].to(torch.int8)
                C2[:, c0 + j] = s2_t2[idx].to(torch.int8)
            err = (w_col - q_col) / Hinv_diag[j]
            Errb[:, j] = err
            if j + 1 < G:
                Wb[:, j + 1:] -= err.unsqueeze(1) * Hinv_b[j, j + 1:].unsqueeze(0)

        Q[:, c0:c1] = Qb
        if c1 < in_f:
            W[:, c1:] -= Errb @ H_inv_chol[c0:c1, c1:]

    Q = Q + beta
    if dead.any():
        Q[:, dead] = 0.0
        C1[:, dead] = 0
        C2[:, dead] = 0

    # Internal consistency: codes/alphas/beta must reconstruct Q on
    # every live column (dead columns reconstruct beta by design).
    recon = reconstruct_from_codes(C1, C2, A1, A2 if kind == "t2" else None,
                                   beta, group_size)
    live = ~dead
    if bool(live.any()):
        max_diff = float((recon[:, live] - Q[:, live]).abs().max().item())
        assert max_diff < 1e-4, (
            f"gptq_block_codes recon error {max_diff:.2e} for {kind} "
            f"(internal consistency, live columns)")
    return {"code1": C1, "code2": C2,
            "alpha1": A1, "alpha2": A2 if kind == "t2" else None,
            "row_bias": beta, "dead_mask": dead, "q": Q}


def precompute_gptq_code_banks(
    fp_weights: Dict[str, torch.Tensor],
    stats: Any,
    cfg: Any,
    compute_device: torch.device,
) -> Dict[str, Dict[str, Dict[str, torch.Tensor]]]:
    """
    Fixed-GPTQ precomputation storing the EXACT discrete codes +
    scales (int8 codes + fp32 alphas/beta on CPU) instead of FP16
    dequantized banks. Peak CPU RAM drops vs the v1 run (26.76 GiB)
    in three ways: (1) int8 codes are 1 byte/param vs 2 bytes for
    fp16 banks, (2) NO INT4 bank is computed (SDT+ never uses it),
    (3) each layer's full Hessian is freed immediately after use.
    Returns {"t1": {name: entry}, "t2": {name: entry}}.
    """
    banks: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {"t1": {}, "t2": {}}
    total = len(fp_weights)
    t0 = time.time()
    n_dead_total = 0
    for idx, (name, w_cpu) in enumerate(fp_weights.items(), start=1):
        w_dev = w_cpu.to(compute_device)
        d_dev = stats.diag_h[name].to(compute_device)

        h_dev = None
        if cfg.use_gptq_diffusion and name in stats.full_h:
            h_dev = stats.full_h[name].to(compute_device)

        gptq_kw = dict(
            group_size=cfg.group_size, block_size=cfg.group_size,
            damp_ratio=cfg.gptq_damp_ratio,
            use_hessian_grid=cfg.use_hessian_grid, n_grid=cfg.n_threshold_grid,
            use_row_bias=cfg.use_row_bias, mode=cfg.mode,
            ratio_min=cfg.alpha2_ratio_min, ratio_max=cfg.alpha2_ratio_max,
            joint_iters=cfg.joint_iters,
        )
        for kind in ("t1", "t2"):
            if h_dev is not None:
                entry = gptq_block_codes(w_dev, h_dev, kind=kind, **gptq_kw)
            else:
                # No full Hessian: plain quantizers with the real diag.
                entry = _plain_quantize_codes(
                    w_dev, d_dev, kind, cfg.group_size, cfg.use_hessian_grid,
                    cfg.n_threshold_grid, cfg.use_row_bias, cfg.mode,
                    cfg.alpha2_ratio_min, cfg.alpha2_ratio_max, cfg.joint_iters)
            entry.pop("q", None)  # Q is only needed for checks, not storage
            banks[kind][name] = {
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in entry.items()
            }
            n_dead_total += int(entry["dead_mask"].sum().item())

        if h_dev is not None:
            stats.full_h.pop(name, None)
            del h_dev
            if torch.cuda.is_available() and idx % 20 == 0:
                torch.cuda.empty_cache()

        if idx % 20 == 0 or idx == total:
            elapsed = time.time() - t0
            print(f"  [GPTQ codes] {idx}/{total} layers done ({elapsed:.1f}s)")
    print(f"  [GPTQ codes] dead input channels total: {n_dead_total} "
          f"(diag_h <= 0; codes forced to 0, mask stored)")
    return banks


class LazyQBank:
    """
    Dict-like read-only view over a GPTQ code bank.

    bank[name] reconstructs that layer's FP16 Q on demand from the
    stored int8 codes + fp32 scales (2-entry LRU cache), so
    delta_kld ranking never materializes both FP16 banks (~5.6 GB
    CPU) at once. Only __getitem__/keys/__contains__/__len__ are
    supported — exactly what the ranking helpers use.
    """

    def __init__(self, code_bank: Dict[str, Dict[str, torch.Tensor]],
                 kind: str, group_size: int = 128, cache_size: int = 2):
        self._bank = code_bank
        self._kind = kind
        self._group_size = group_size
        self._cache_size = cache_size
        self._cache: Dict[str, torch.Tensor] = {}
        self._order: List[str] = []

    def keys(self):
        return self._bank.keys()

    def __contains__(self, name: str) -> bool:
        return name in self._bank

    def __len__(self) -> int:
        return len(self._bank)

    def __getitem__(self, name: str) -> torch.Tensor:
        if name in self._cache:
            return self._cache[name]
        e = self._bank[name]
        q = reconstruct_from_codes(
            e["code1"], e["code2"], e["alpha1"], e["alpha2"],
            e["row_bias"], self._group_size)
        if bool(e["dead_mask"].any()):
            q = q.clone()
            q[:, e["dead_mask"]] = 0.0
        q16 = q.to(torch.float16)
        self._cache[name] = q16
        self._order.append(name)
        while len(self._order) > self._cache_size:
            old = self._order.pop(0)
            self._cache.pop(old, None)
        return q16


def discreteness_stats(
    q: torch.Tensor, row_bias: torch.Tensor, group_size: int = 128
) -> Dict[str, Any]:
    """Per-group unique counts of (Q - row_bias); mirrors the audit script."""
    qc = (q.detach().to(torch.float32) - row_bias.detach().to(torch.float32))
    out_f, in_f = qc.shape
    pad = (group_size - in_f % group_size) % group_size
    if pad:
        qc = F.pad(qc, (0, pad), value=0.0)
    g = qc.view(out_f, -1, group_size)
    worst = 0
    n_le3 = n_le9 = total = 0
    for gi in range(g.shape[1]):
        srt, _ = torch.sort(g[:, gi, :], dim=1)
        uniq = (srt[:, 1:] != srt[:, :-1]).sum(dim=1) + 1  # [O]
        worst = max(worst, int(uniq.max().item()))
        n_le3 += int((uniq <= 3).sum().item())
        n_le9 += int((uniq <= 9).sum().item())
        total += int(uniq.numel())
    return {
        "max_unique_per_group": worst,
        "frac_groups_le3": round(n_le3 / max(1, total), 4),
        "frac_groups_le9": round(n_le9 / max(1, total), 4),
        "finite": bool(torch.isfinite(q).all().item()),
    }


def _softplus_inv(a: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.expm1(a.clamp_min(1e-6)) + 1e-12)


def _logit(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-4, 1.0 - 1e-4)
    return torch.log(p / (1.0 - p))


# ---------------------------------------------------------------------------
# SDT+ linear layers
# ---------------------------------------------------------------------------

def _alpha_from_raw(raw_a1: torch.Tensor, raw_r: Optional[torch.Tensor], kind: str,
                    ratio_min: float, ratio_max: float) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """alpha1 = softplus(raw_a1) > 0; alpha2 = alpha1 * ratio with the
    ratio parameterized by sigmoid so 0.25 <= alpha2/alpha1 <= 0.44
    holds BY CONSTRUCTION (never by a post-hoc clamp)."""
    a1 = F.softplus(raw_a1).clamp_min(1e-8)
    if kind == "t2" and raw_r is not None:
        ratio = ratio_min + (ratio_max - ratio_min) * torch.sigmoid(raw_r)
        return a1, a1 * ratio
    return a1, None


class SDTPlusLinear(nn.Module):
    """
    Quantized linear for SDT+ Stage A / final student.

    Frozen int8 ternary codes (code1, code2) + TRAINABLE continuous
    per-group alpha1/alpha2 (fp32 [O, G]) and row_bias (fp32 [O, 1]).
    Forward reconstructs W = code1*alpha1 + code2*alpha2 + row_bias in
    fp32, casts to the input dtype, and applies the same per-token
    INT8 activation fake-quant as QuantizedLinearWrapper (W1.58A8).
    """

    def __init__(self, in_features: int, out_features: int, kind: str,
                 group_size: int = 128, act_quant: str = "int8_per_token",
                 ratio_min: float = 0.25, ratio_max: float = 0.44):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.kind = kind
        self.group_size = group_size
        self.act_quant = act_quant
        self.ratio_min = ratio_min
        self.ratio_max = ratio_max
        n_groups = (in_features + group_size - 1) // group_size
        self.register_buffer("code1", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("code2", torch.zeros(out_features, in_features, dtype=torch.int8))
        # Dead input channels (diag_h <= 0) from the GPTQ code bank:
        # their codes are 0 and the effective weight is forced to 0.
        self.register_buffer("dead_mask", torch.zeros(in_features, dtype=torch.bool))
        self.raw_a1 = nn.Parameter(torch.zeros(out_features, n_groups))
        self.raw_r = nn.Parameter(torch.zeros(out_features, n_groups)) if kind == "t2" else None
        self.row_bias = nn.Parameter(torch.zeros(out_features, 1))

    @classmethod
    def from_codes(cls, entry: Dict[str, torch.Tensor], kind: str,
                   cfg: "PlusConfig") -> "SDTPlusLinear":
        """Init directly from a gptq_block_codes entry — the exact
        codes/scales the GPTQ loop itself produced. NO reverse
        engineering from a dequantized tensor (that crashed v1)."""
        out_f, in_f = entry["code1"].shape
        mod = cls(in_f, out_f, kind, cfg.group_size, cfg.act_quant,
                  cfg.alpha2_ratio_min, cfg.alpha2_ratio_max)
        with torch.no_grad():
            mod.code1.copy_(entry["code1"])
            mod.code2.copy_(entry["code2"])
            mod.raw_a1.copy_(_softplus_inv(entry["alpha1"].to(torch.float32)))
            if kind == "t2":
                ratio = (entry["alpha2"].to(torch.float32)
                         / entry["alpha1"].to(torch.float32).clamp_min(1e-8)).clamp(
                    cfg.alpha2_ratio_min + 0.01, cfg.alpha2_ratio_max - 0.01)
                p = (ratio - cfg.alpha2_ratio_min) / (cfg.alpha2_ratio_max - cfg.alpha2_ratio_min)
                mod.raw_r.copy_(_logit(p))
            mod.row_bias.copy_(entry["row_bias"].to(torch.float32))
            if entry.get("dead_mask") is not None:
                mod.dead_mask.copy_(entry["dead_mask"].to(torch.bool))
        return mod

    def alphas(self) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return _alpha_from_raw(self.raw_a1, self.raw_r, self.kind,
                               self.ratio_min, self.ratio_max)

    def weight_matrix(self) -> torch.Tensor:
        a1, a2 = self.alphas()
        q = reconstruct_from_codes(self.code1, self.code2, a1, a2,
                                   self.row_bias, self.group_size)
        if bool(self.dead_mask.any()):
            q = torch.where(self.dead_mask.unsqueeze(0),
                            torch.zeros_like(q), q)
        return q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_quant == "int8_per_token":
            x = QuantizedLinearWrapper._quant_act_int8_per_token(x)
        w = self.weight_matrix().to(x.dtype)
        return F.linear(x, w, None)

    def trainable_params(self) -> List[nn.Parameter]:
        ps = [self.raw_a1, self.row_bias]
        if self.raw_r is not None:
            ps.append(self.raw_r)
        return ps


class STELinear(nn.Module):
    """
    Straight-Through Estimator linear for Stage B block-wise recovery.

    Latent fp32 weights are optimized directly; each forward snaps them
    to the exact per-group 3/9-level grid (STE: gradient flows through
    the snap unchanged). alpha1/alpha2/row_bias are jointly optimized
    with the same ratio parameterization as SDTPlusLinear.
    After training, hard_snap() returns the frozen discrete codes.
    """

    def __init__(self, latent_w: torch.Tensor, kind: str,
                 alpha1: torch.Tensor, alpha2: Optional[torch.Tensor],
                 row_bias: torch.Tensor, group_size: int = 128,
                 act_quant: str = "int8_per_token",
                 ratio_min: float = 0.25, ratio_max: float = 0.44):
        super().__init__()
        self.kind = kind
        self.group_size = group_size
        self.act_quant = act_quant
        self.ratio_min = ratio_min
        self.ratio_max = ratio_max
        self.latent = nn.Parameter(latent_w.detach().to(torch.float32).clone())
        self.raw_a1 = nn.Parameter(_softplus_inv(alpha1.to(torch.float32)))
        self.raw_r = None
        if kind == "t2":
            ratio = (alpha2.to(torch.float32) / alpha1.to(torch.float32).clamp_min(1e-8)).clamp(
                ratio_min + 0.01, ratio_max - 0.01)
            p = (ratio - ratio_min) / (ratio_max - ratio_min)
            self.raw_r = nn.Parameter(_logit(p))
        self.row_bias = nn.Parameter(row_bias.detach().to(torch.float32).clone())

    def alphas(self) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return _alpha_from_raw(self.raw_a1, self.raw_r, self.kind,
                               self.ratio_min, self.ratio_max)

    def snapped_weight(self) -> torch.Tensor:
        a1, a2 = self.alphas()
        centered = self.latent - self.row_bias
        c1, c2 = snap_codes(centered, a1, a2, self.kind, self.group_size)
        return reconstruct_from_codes(c1, c2, a1, a2, self.row_bias, self.group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_quant == "int8_per_token":
            x = QuantizedLinearWrapper._quant_act_int8_per_token(x)
        wq = self.snapped_weight()
        # STE: forward value is the snapped weight; the gradient flows
        # straight through to the latent weights AND through wq's
        # alpha/bias dependence (codes are constants from the argmin).
        w_ste = wq + (self.latent - self.latent.detach())
        return F.linear(x, w_ste.to(x.dtype), None)

    def hard_snap(self) -> Dict[str, torch.Tensor]:
        """Freeze the discrete codes at the final latent values."""
        a1, a2 = self.alphas()
        centered = (self.latent.detach() - self.row_bias.detach())
        c1, c2 = snap_codes(centered, a1.detach(), a2.detach() if a2 is not None else None,
                            self.kind, self.group_size)
        return {"code1": c1, "code2": c2, "alpha1": a1.detach(),
                "alpha2": a2.detach() if a2 is not None else None,
                "row_bias": self.row_bias.detach()}

    def trainable_params(self) -> List[nn.Parameter]:
        ps = [self.latent, self.raw_a1, self.row_bias]
        if self.raw_r is not None:
            ps.append(self.raw_r)
        return ps


# ---------------------------------------------------------------------------
# Recovery corpus (public only, zero overlap with held-out eval)
# ---------------------------------------------------------------------------

def _norm_text(t: str) -> str:
    return " ".join(str(t).split()).strip()


def assert_zero_overlap(corpus: Sequence[str], eval_slices: Dict[str, List[str]],
                        gen_probes: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """
    MANDATORY: 0 exact text overlap between the recovery corpus and
    both the held-out KLD eval slices AND the generation probes.
    Raises AssertionError on any exact (whitespace-normalized) match.
    """
    protected: Dict[str, str] = {}
    for sname, texts in eval_slices.items():
        for t in texts:
            protected[_norm_text(t)] = f"eval:{sname}"
    for p in gen_probes:
        protected[_norm_text(p["prompt"])] = f"probe:{p['id']}"
    hits = 0
    for i, text in enumerate(corpus):
        key = _norm_text(text)
        if key in protected:
            hits += 1
            raise AssertionError(
                f"OVERLAP VIOLATION: corpus[{i}] exactly matches {protected[key]}"
            )
    return {"n_corpus": len(corpus), "n_protected": len(protected), "hits": hits}


_FALLBACK_GENERAL = [
    "The city archive preserves maps, letters and photographs from three centuries of trade. "
    "Each morning the archivist opens the reading room, checks humidity in the vaults, and logs "
    "every request in a bound ledger before the first visitor arrives.",
    "A small river runs behind the mill, turning the wheel only when the spring melt raises the "
    "water level. The miller watches the gauge, adjusts the sluice, and grinds grain in small "
    "batches so the flour stays cool and the stone does not glaze.",
    "When the orchestra rehearses a new piece, the conductor first reads the score alone, marking "
    "the passages where the strings must soften so the woodwinds can be heard. The first full "
    "run-through is always slower than the performance tempo.",
    "The lighthouse keeper records the wind, the visibility and the lamp hours in a daily log. "
    "On foggy nights the foghorn sounds every ninety seconds, and passing ships answer with "
    "their own horns to confirm their position.",
    "A beekeeper inspects each hive in late spring, checking for a laying queen, enough stored "
    "honey, and signs of mites. Frames with capped brood are moved to the upper box so the "
    "colony has room to expand before the summer flow.",
    "The mountain trail climbs through pine forest, crosses a wooden bridge over a stream, and "
    "reaches a stone shelter at the ridge. Hikers sign the guest book there and check the "
    "weather board before deciding whether to continue to the summit.",
    "In the workshop, the carpenter planes a board until the shavings curl in even ribbons, then "
    "checks the edge against a straight rule. A joint that fits without force will hold for "
    "decades; one forced together will open at the first change of season.",
    "The observatory dome opens only after the evening dew point is checked. The telescope is "
    "pointed at a calibration star first, then slewed to the target, and each exposure is "
    "logged with the filter, the exposure time and the sky quality.",
]

_FALLBACK_JSON_TOOL = [
    'System: Respond ONLY with valid JSON.\nTools: [{"name": "book_room", "parameters": {"room": "string", "nights": "int", "guests": "int"}}]\n'
    'User: Book a double room for 3 nights for 2 guests.\nAssistant: <think>Use book_room with room=double, nights=3, guests=2.</think>\n'
    '{"name": "book_room", "arguments": {"room": "double", "nights": 3, "guests": 2}}',
    'System: Respond ONLY with valid JSON.\nTools: [{"name": "order_parts", "parameters": {"part_id": "string", "quantity": "int", "urgent": "boolean"}}]\n'
    'User: Order 12 units of part BX-220, not urgent.\nAssistant: <think>Use order_parts with part_id=BX-220, quantity=12, urgent=false.</think>\n'
    '{"name": "order_parts", "arguments": {"part_id": "BX-220", "quantity": 12, "urgent": false}}',
    'System: Respond ONLY with valid JSON.\nTools: [{"name": "set_reminder", "parameters": {"text": "string", "minutes": "int"}}]\n'
    'User: Remind me to water the plants in 45 minutes.\nAssistant: <think>Use set_reminder with text and minutes=45.</think>\n'
    '{"name": "set_reminder", "arguments": {"text": "water the plants", "minutes": 45}}',
    'System: Return strict JSON {"status": string, "count": int}.\n'
    'User: Count the open tickets in queue north and report the status.\nAssistant: <think>Produce JSON with status and count fields.</think>\n'
    '{"status": "open", "count": 7}',
]

_FALLBACK_CODE = [
    "System: Write clean Python without extra commentary.\nUser: Implement a function that returns the sum of squares of a list of numbers.\n"
    "Assistant: <think>Loop and accumulate x*x.</think>\n```python\ndef sum_squares(xs):\n    total = 0\n    for x in xs:\n        total += x * x\n    return total\n```",
    "System: Write clean Python without extra commentary.\nUser: Implement a function that checks whether a string contains only digits.\n"
    "Assistant: <think>Use str.isdigit after stripping whitespace.</think>\n```python\ndef only_digits(s):\n    return s.strip().isdigit()\n```",
]


def _builtin_fallback_corpus(n_needed: int, seed: int = 42) -> List[str]:
    """Original inline texts (never overlapping eval/probes) used when
    every dataset fetch fails. Templates are varied by index so the
    sequences are distinct."""
    rng = random.Random(seed)
    base = _FALLBACK_GENERAL + _FALLBACK_JSON_TOOL + _FALLBACK_CODE
    out: List[str] = []
    i = 0
    while len(out) < n_needed:
        t = base[i % len(base)]
        out.append(f"{t}\n[recovery-example {i}]")
        i += 1
    rng.shuffle(out)
    return out


def _try_stream_texts(dataset: str, config: Optional[str], field: str,
                      limit: int) -> List[str]:
    """Stream `limit` non-empty texts from a public HF dataset."""
    from datasets import load_dataset  # lazy: datasets may be absent locally
    ds = load_dataset(dataset, config, split="train", streaming=True)
    out: List[str] = []
    for rec in ds:
        text = str(rec.get(field, "") or "").strip()
        if len(text) < 200:
            continue
        out.append(text[:4000])
        if len(out) >= limit:
            break
    return out


def _try_function_calling_texts(limit: int) -> List[str]:
    """glaive function-calling examples, rendered as tool-call text.

    NOTE (v1 bug): `chat` here is a plain STRING
    ("USER: ...\\n\\nASSISTANT: ..."), not a list of role/content
    dicts — the old parser iterated it as a list and produced 0
    sequences. Verified 2026-12-08: the dataset streams fine.
    """
    from datasets import load_dataset
    ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train", streaming=True)
    out: List[str] = []
    for rec in ds:
        try:
            system = str(rec.get("system", "") or "")
            chat = rec.get("chat", "") or ""
            funcs = rec.get("functions", "") or ""
            parts = []
            if system:
                parts.append(f"System: {system}")
            if funcs:
                parts.append(f"Tools: {funcs}")
            if isinstance(chat, str):
                parts.append(chat)
            else:  # list of {role, content} dicts (defensive)
                for msg in chat:
                    role = str(msg.get("role", "")).capitalize()
                    parts.append(f"{role}: {msg.get('content', '')}")
            text = "\n".join(parts).strip()
        except Exception:
            continue
        if len(text) < 200:
            continue
        out.append(text[:4000])
        if len(out) >= limit:
            break
    return out


def _try_hermes_function_calling_texts(limit: int) -> List[str]:
    """NousResearch/hermes-function-calling-v1 (verified 2026-12-08):
    `conversations` and `tools` are JSON strings. Rendered as
    System + Tools + Human/Assistant turns (assistant turns carry the
    function-call JSON)."""
    import json as _json
    from datasets import load_dataset
    ds = load_dataset("NousResearch/hermes-function-calling-v1", split="train", streaming=True)
    out: List[str] = []
    for rec in ds:
        try:
            def _parse(v):
                if isinstance(v, str):
                    try:
                        return _json.loads(v)
                    except Exception:
                        return v
                return v
            convs = _parse(rec.get("conversations", []))
            tools = _parse(rec.get("tools", []))
            parts = []
            if tools:
                parts.append(f"Tools: {_json.dumps(tools)[:2000]}")
            if isinstance(convs, list):
                for msg in convs:
                    frm = str(msg.get("from", "")).lower()
                    role = {"system": "System", "human": "User", "gpt": "Assistant"}.get(frm, frm.capitalize())
                    parts.append(f"{role}: {msg.get('value', '')}")
            elif isinstance(convs, str):
                parts.append(convs)
            text = "\n".join(parts).strip()
        except Exception:
            continue
        if len(text) < 200:
            continue
        out.append(text[:4000])
        if len(out) >= limit:
            break
    return out


def _try_python_code_texts(limit: int) -> List[str]:
    """iamtarun/python_code_instructions_18k_alpaca (verified
    2026-12-08): instruction/input/output code examples, rendered as
    Instruction + Input + Output text."""
    from datasets import load_dataset
    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
    out: List[str] = []
    for rec in ds:
        try:
            instr = str(rec.get("instruction", "") or "")
            inp = str(rec.get("input", "") or "")
            outp = str(rec.get("output", "") or "")
            parts = [f"Instruction: {instr}"]
            if inp:
                parts.append(f"Input: {inp}")
            if outp:
                parts.append(f"Output:\n{outp}")
            text = "\n".join(parts).strip()
        except Exception:
            continue
        if len(text) < 200:
            continue
        out.append(text[:4000])
        if len(out) >= limit:
            break
    return out


def build_recovery_corpus(n: int = 192, seed: int = 42,
                          force_fallback: bool = False) -> Tuple[List[str], Dict[str, int]]:
    """
    Small public recovery corpus (~128-256 seqs): general text from
    wikitext-2 (Salesforce/wikitext, NOT bare "wikitext" — HF hub
    2.6.0 requires namespace/name) + c4 streaming, structured
    JSON/tool-call examples from NousResearch/hermes-function-calling-v1
    and code from iamtarun/python_code_instructions_18k_alpaca
    (both verified to yield >0 sequences, 2026-12-08), glaive
    function-calling as an extra source. Any failed fetch falls back
    cleanly to the built-in corpus. Target: <20% builtin fallback.
    Returns (texts, sources). The caller MUST run
    assert_zero_overlap + assert_public_calibration_records on the
    result (done inside run_recovery; also done here for the fallback).
    """
    texts: List[str] = []
    sources: Dict[str, int] = {}
    if not force_fallback:
        for name, fn in (
            ("wikitext", lambda: _try_stream_texts("Salesforce/wikitext", "wikitext-2-raw-v1", "text", 96)),
            ("c4", lambda: _try_stream_texts("allenai/c4", "en", "text", 64)),
            ("hermes-fc", lambda: _try_hermes_function_calling_texts(16)),
            ("python-code", lambda: _try_python_code_texts(16)),
            ("glaive-fc", lambda: _try_function_calling_texts(16)),
        ):
            try:
                got = fn()
                sources[name] = len(got)
                texts.extend(got)
                print(f"      corpus: {name} -> {len(got)} sequences")
            except Exception as exc:  # clean fallback per source
                sources[name] = 0
                print(f"      corpus: {name} FAILED ({type(exc).__name__}: {exc}); continuing")
    if len(texts) < n:
        need = n - len(texts)
        fb = _builtin_fallback_corpus(need, seed=seed)
        sources["builtin-fallback"] = len(fb)
        texts.extend(fb)
        print(f"      corpus: builtin-fallback -> {len(fb)} sequences")
    # Deduplicate (exact normalized text) and shuffle deterministically.
    seen, uniq = set(), []
    for t in texts:
        k = _norm_text(t)
        if k and k not in seen:
            seen.add(k)
            uniq.append(t)
    rng = random.Random(seed)
    rng.shuffle(uniq)
    print(f"      corpus: total {len(uniq)} unique sequences (sources: {sources})")
    return uniq[:n], sources


# ---------------------------------------------------------------------------
# Student construction (exact PTQ init -> SDT+ trainable layers)
# ---------------------------------------------------------------------------

def wrap_student(model: nn.Module, plan: Dict[str, Dict[str, Any]],
                 code_banks: Dict[str, Dict[str, Dict[str, torch.Tensor]]],
                 cfg: PlusConfig) -> Dict[str, SDTPlusLinear]:
    """Replace every target nn.Linear with an SDTPlusLinear initialized
    DIRECTLY from the Fixed-GPTQ code bank entry for its plan kind
    (exact codes/scales the GPTQ loop produced — no reverse
    engineering from a dequantized tensor)."""
    targets = discover_target_linear_layers(model)
    wrapped: Dict[str, SDTPlusLinear] = {}
    for name, mod in targets.items():
        kind = plan[name]["kind"]
        if kind == "row_mixed":
            raise ValueError("row_mixed plans are not supported by SDT+ (matrix only)")
        entry = code_banks[kind][name]
        plus = SDTPlusLinear.from_codes(entry, kind, cfg).to(mod.weight.device)
        set_module_by_name(model, name, plus)
        wrapped[name] = plus
    return wrapped


def student_trainable_groups(model: nn.Module) -> List[Dict[str, Any]]:
    """Stage A trainable params: SDT+ scales/biases (fp32) + RMSNorm
    weights (fp16 in-model, trained with their own lr group)."""
    scale_ps, norm_ps = [], []
    for mod in model.modules():
        if isinstance(mod, SDTPlusLinear):
            scale_ps.extend(mod.trainable_params())
        elif mod.__class__.__name__ in ("Qwen3RMSNorm", "RMSNorm") and hasattr(mod, "weight"):
            if mod.weight is not None and mod.weight.requires_grad:
                norm_ps.append(mod.weight)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in scale_ps + norm_ps:
        p.requires_grad_(True)
    return [
        {"params": scale_ps, "lr": None},  # lr filled by caller
        {"params": norm_ps, "lr": None},
    ]


def tokenize_batch(tokenizer: Any, texts: Sequence[str], seq_len: int,
                   device: torch.device) -> torch.Tensor:
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    enc = tokenizer(list(texts), return_tensors="pt", truncation=True,
                    max_length=seq_len, padding="max_length")
    return enc["input_ids"].to(device)


def forward_kl_loss(student_logits: torch.Tensor, teacher_log_p: torch.Tensor,
                    weights: torch.Tensor) -> torch.Tensor:
    """
    Forward KL KL(p_teacher || p_student) per next-token position,
    weighted by critical-token weights. student_logits [B, T, V] (raw),
    teacher_log_p [B, T, V] fp32 log-probs, weights [B, T].
    Positions are shifted: predict token t+1 from position t.
    """
    s_log_p = F.log_softmax(student_logits[:, :-1, :].to(torch.float32), dim=-1)
    t_log_p = teacher_log_p[:, :-1, :]
    t_p = t_log_p.exp()
    kl_tok = (t_p * (t_log_p - s_log_p)).sum(dim=-1).clamp_min(0.0)  # [B, T-1]
    w = weights[:, :-1].to(torch.float32)
    return (kl_tok * w).sum() / w.sum().clamp_min(1.0)


def run_stage_a(student: nn.Module, teacher: nn.Module, tokenizer: Any,
                corpus: Sequence[str], cfg: PlusConfig, steps: int, lr_scales: float,
                lr_norms: float, tag: str) -> Dict[str, Any]:
    """E2E forward-KL training of scales/biases/norms with frozen codes."""
    student_dev = next(student.parameters()).device
    teacher_dev = next(teacher.parameters()).device
    student.train()
    teacher.eval()
    student.config.use_cache = False
    try:
        student.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        student.enable_input_require_grads()
    except Exception as exc:
        print(f"      [{tag}] gradient checkpointing unavailable: {exc}")

    groups = student_trainable_groups(student)
    groups[0]["lr"] = lr_scales
    groups[1]["lr"] = lr_norms
    opt = torch.optim.AdamW([g for g in groups if g["params"]],
                            betas=(0.9, 0.95), weight_decay=0.0)
    warmup = 10
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1.0 + math.cos(math.pi * s / max(1, steps)))
    )

    rng = random.Random(cfg.seed)
    t0 = time.time()
    losses: List[float] = []
    for step in range(steps):
        batch_texts = [corpus[rng.randrange(len(corpus))] for _ in range(cfg.batch_a)]
        ids_s = tokenize_batch(tokenizer, batch_texts, cfg.seq_len, student_dev)
        ids_t = ids_s.to(teacher_dev)
        with torch.no_grad():
            t_logits = teacher(input_ids=ids_t, use_cache=False).logits
            t_log_p = F.log_softmax(t_logits.to(torch.float32), dim=-1)
        w = compute_critical_token_weights(ids_s, tokenizer, boost=cfg.kl_boost).to(student_dev)
        # Chunked student forward + KL over positions (vocab 151k).
        opt.zero_grad(set_to_none=True)
        s_logits = student(input_ids=ids_s, use_cache=False).logits
        loss = forward_kl_loss(s_logits, t_log_p.to(student_dev), w)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        if (step + 1) % 20 == 0 or step == 0:
            print(f"      [{tag}] step {step+1}/{steps} KL={loss.item():.5f} "
                  f"({(time.time()-t0)/60:.1f} min)", flush=True)
        del s_logits, t_logits, t_log_p
    student.eval()
    return {"tag": tag, "steps": steps, "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "loss_mean_last20": float(sum(losses[-20:]) / max(1, len(losses[-20:]))) if losses else None,
            "wall_min": round((time.time() - t0) / 60, 2),
            **peak_mem_gib()}


# ---------------------------------------------------------------------------
# Stage B: block-wise STE recovery
# ---------------------------------------------------------------------------

def _block_call_kwargs(block: nn.Module) -> set:
    try:
        return set(inspect.signature(block.forward).parameters)
    except Exception:
        return set()


def capture_block_io(model: nn.Module, layer_idx: int, tokenizer: Any,
                     texts: Sequence[str], seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run full forwards and capture (input, output) hidden states of
    model.layers[layer_idx] over all `texts`. Returns fp32 tensors on
    the model's device."""
    dev = next(model.parameters()).device
    block = model.model.layers[layer_idx]
    xs: List[torch.Tensor] = []
    ys: List[torch.Tensor] = []
    h_in = block.register_forward_hook(
        lambda m, args, out: xs.append(args[0].detach().to(torch.float32)))
    h_out = block.register_forward_hook(
        lambda m, args, out: ys.append(
            (out[0] if isinstance(out, tuple) else out).detach().to(torch.float32)))
    try:
        with torch.no_grad():
            for i in range(0, len(texts), 4):
                ids = tokenize_batch(tokenizer, texts[i:i + 4], seq_len, dev)
                model(input_ids=ids, use_cache=False)
    finally:
        h_in.remove()
        h_out.remove()
    x_cat = torch.cat(xs, dim=0)
    y_cat = torch.cat(ys, dim=0)
    assert x_cat.shape == y_cat.shape, \
        f"block {layer_idx} io shape mismatch {x_cat.shape} vs {y_cat.shape}"
    return x_cat, y_cat


def _weighted_mse(y_hat: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Critical-token-weighted MSE for Stage B block training (v3).
    w is per-token [B, T]; it is renormalized to mean 1.0 over the
    batch so the loss scale matches plain MSE. Pure tensor op."""
    w32 = w.to(dtype=torch.float32)
    w_norm = w32 / w32.mean().clamp_min(1e-8)
    return ((y_hat - y) ** 2 * w_norm.unsqueeze(-1)).mean()


def train_one_block(student: nn.Module, teacher: nn.Module, layer_idx: int,
                    tokenizer: Any, corpus: Sequence[str], cfg: PlusConfig,
                    fp_weights: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """STE-train a single block, hard-snap its codes, write back.

    v3: the block reconstruction loss is critical-token-weighted MSE
    (compute_critical_token_weights, boost=cfg.kl_boost, renormalized
    to mean weight 1.0 per batch) so structural JSON/tool tokens count
    more than filler tokens — the same principle Stage A applies with
    forward KL. Capture, STE, hard_snap, discreteness checks and
    checkpoints are unchanged; mse_before/mse_after stay PLAIN MSE so
    they remain comparable to v2 logs.
    """
    t0 = time.time()
    s_dev = next(student.parameters()).device
    rng = random.Random(cfg.seed + 1000 + layer_idx)
    cap_texts = [corpus[rng.randrange(len(corpus))] for _ in range(cfg.capture_seqs)]
    x_fp, y_fp = capture_block_io(teacher, layer_idx, tokenizer, cap_texts, cfg.seq_len)
    x_q, _ = capture_block_io(student, layer_idx, tokenizer, cap_texts, cfg.seq_len)
    y_fp = y_fp.to(s_dev)
    x_q = x_q.to(s_dev)
    # Per-token critical weights for the SAME capture texts, tokenized
    # identically to capture_block_io (tokenize_batch, seq_len) so the
    # [N, T] weights align with the [N, T, H] hidden states.
    cap_ids = tokenize_batch(tokenizer, cap_texts, cfg.seq_len, s_dev)
    tok_w = compute_critical_token_weights(cap_ids, tokenizer, boost=cfg.kl_boost)
    rotary_emb = getattr(student.model, "rotary_emb", None)
    input_drift = float(F.mse_loss(x_q, x_fp.to(s_dev)).item())
    with torch.no_grad():
        mse_before = float(F.mse_loss(
            _call_block_direct(student.model.layers[layer_idx], x_q, s_dev, rotary_emb),
            y_fp).item())

    # Trainable fp32 copy of the student block, linears swapped to STE.
    import copy
    block = copy.deepcopy(student.model.layers[layer_idx]).to(torch.float32).to(s_dev)
    ste_linears: Dict[str, STELinear] = {}
    for name, mod in list(block.named_modules()):
        if isinstance(mod, SDTPlusLinear):
            a1, a2 = mod.alphas()
            latent = fp_weights[_layer_full_name(layer_idx, name)].to(torch.float32) \
                if _layer_full_name(layer_idx, name) in fp_weights else \
                mod.weight_matrix().detach().to(torch.float32)
            ste = STELinear(latent, mod.kind, a1.detach(), a2.detach() if a2 is not None else None,
                            mod.row_bias.detach(), cfg.group_size, cfg.act_quant,
                            cfg.alpha2_ratio_min, cfg.alpha2_ratio_max).to(s_dev)
            parent, attr = _split_name(block, name)
            setattr(parent, attr, ste)
            ste_linears[name] = ste
    params: List[nn.Parameter] = []
    for mod in block.modules():
        if isinstance(mod, STELinear):
            params.extend(mod.trainable_params())
        elif mod.__class__.__name__ in ("Qwen3RMSNorm", "RMSNorm") and hasattr(mod, "weight"):
            if mod.weight is not None:
                mod.weight.requires_grad_(True)
                params.append(mod.weight)
    trainable_ids = {id(p) for p in params}
    for p in block.parameters():
        if id(p) not in trainable_ids:
            p.requires_grad_(False)
    opt = torch.optim.AdamW(params, lr=cfg.lr_block, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1.0 + math.cos(math.pi * s / max(1, cfg.steps_per_block))))
    n = x_q.shape[0]
    losses: List[float] = []
    for step in range(cfg.steps_per_block):
        idx = torch.randperm(n, device=s_dev)[:cfg.batch_block]
        xb, yb = x_q[idx], y_fp[idx]
        opt.zero_grad(set_to_none=True)
        yb_hat = _call_block_direct(block, xb, s_dev, rotary_emb)
        loss = _weighted_mse(yb_hat, yb, tok_w[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
    with torch.no_grad():
        mse_after = float(F.mse_loss(
            _call_block_direct(block, x_q, s_dev, rotary_emb), y_fp).item())

    # Hard-snap & freeze: write codes/alphas/bias/norms back into the student block.
    tgt_block = student.model.layers[layer_idx]
    with torch.no_grad():
        for name, ste in ste_linears.items():
            snap = ste.hard_snap()
            parent, attr = _split_name(tgt_block, name)
            plus = getattr(parent, attr)
            assert isinstance(plus, SDTPlusLinear)
            plus.code1.copy_(snap["code1"].to(plus.code1.device))
            plus.code2.copy_(snap["code2"].to(plus.code2.device))
            plus.raw_a1.copy_(_softplus_inv(snap["alpha1"]).to(plus.raw_a1.device))
            if plus.kind == "t2":
                ratio = (snap["alpha2"] / snap["alpha1"].clamp_min(1e-8)).clamp(
                    cfg.alpha2_ratio_min + 0.01, cfg.alpha2_ratio_max - 0.01)
                p = (ratio - cfg.alpha2_ratio_min) / (cfg.alpha2_ratio_max - cfg.alpha2_ratio_min)
                plus.raw_r.copy_(_logit(p).to(plus.raw_r.device))
            plus.row_bias.copy_(snap["row_bias"].to(plus.row_bias.device))
        for name, mod in block.named_modules():
            if mod.__class__.__name__ in ("Qwen3RMSNorm", "RMSNorm") and hasattr(mod, "weight"):
                tgt = _get_by_path(tgt_block, name)
                tgt.weight.copy_(mod.weight.detach().to(tgt.weight.device))
    del block, ste_linears
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"      [StageB] block {layer_idx:02d} MSE {mse_before:.6f} -> {mse_after:.6f} "
          f"(input drift {input_drift:.6f}) ({(time.time()-t0)/60:.1f} min)", flush=True)
    return {"layer": layer_idx, "mse_before": round(mse_before, 6),
            "mse_after": round(mse_after, 6),
            "input_drift_mse": round(input_drift, 6),
            "loss_weighting": f"critical-token-weighted MSE boost={cfg.kl_boost}",
            "weighted_loss_last": round(losses[-1], 6) if losses else None,
            "wall_min": round((time.time() - t0) / 60, 2)}


def _split_name(root: nn.Module, dotted: str) -> Tuple[nn.Module, str]:
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def _get_by_path(root: nn.Module, dotted: str) -> nn.Module:
    cur = root
    for p in dotted.split("."):
        cur = getattr(cur, p)
    return cur


def _layer_full_name(layer_idx: int, sub_name: str) -> str:
    return f"model.layers.{layer_idx}.{sub_name}"


def _call_block_direct(block: nn.Module, hidden: torch.Tensor,
                       device: torch.device,
                       rotary_emb: Optional[nn.Module] = None) -> torch.Tensor:
    """Call one decoder layer standalone with correct rotary embeddings.
    Qwen3 keeps rotary on the MODEL (model.rotary_emb), not on the
    block, so the caller passes it in. position_embeddings are computed
    from it when the layer accepts them; position_ids are passed too."""
    kwargs = _block_call_kwargs(block)
    bsz, seq, hid = hidden.shape
    pos_ids = torch.arange(seq, device=device).unsqueeze(0).expand(bsz, -1)
    call: Dict[str, Any] = {}
    if "position_ids" in kwargs:
        call["position_ids"] = pos_ids
    if "position_embeddings" in kwargs and rotary_emb is not None:
        call["position_embeddings"] = rotary_emb(hidden, pos_ids)
    out = block(hidden, **call)
    if isinstance(out, tuple):
        return out[0]
    return out


# ---------------------------------------------------------------------------
# Post-recovery audits & evaluation
# ---------------------------------------------------------------------------

def audit_student_discreteness(model: nn.Module, plan: Dict[str, Dict[str, Any]],
                               group_size: int = 128) -> Dict[str, Any]:
    """
    MANDATORY before reporting ANY eval number: every T1 layer must
    have max_unique_per_group(Q - row_bias) <= 3 and every T2 layer
    <= 9, frac == 1.0, zero NaN/Inf. Raises AssertionError otherwise.
    """
    per_layer: Dict[str, Dict[str, Any]] = {}
    worst_t1 = worst_t2 = 0
    for name, spec in plan.items():
        mod = get_module_by_name(model, name)
        assert isinstance(mod, SDTPlusLinear), f"{name} is not SDTPlusLinear"
        q = mod.weight_matrix().detach()
        # Dead columns (diag_h <= 0) have effective weight 0 but
        # reconstruct beta; count them as the 0 level, not as -beta.
        if bool(mod.dead_mask.any()):
            q = q.clone()
            q[:, mod.dead_mask] = mod.row_bias.detach()  # [O, 1] broadcasts
        st = discreteness_stats(q, mod.row_bias.detach(), group_size)
        limit = 3 if spec["kind"] == "t1" else 9
        frac_key = "frac_groups_le3" if spec["kind"] == "t1" else "frac_groups_le9"
        assert st["finite"], f"{name}: NaN/Inf in recovered weights"
        assert st["max_unique_per_group"] <= limit, (
            f"{name}: max_unique_per_group={st['max_unique_per_group']} > {limit}")
        assert st[frac_key] == 1.0, f"{name}: {frac_key}={st[frac_key]} != 1.0"
        if spec["kind"] == "t1":
            worst_t1 = max(worst_t1, st["max_unique_per_group"])
        else:
            worst_t2 = max(worst_t2, st["max_unique_per_group"])
        per_layer[name] = {"kind": spec["kind"], **st}
    return {"passed": True, "worst_t1_max_unique": worst_t1,
            "worst_t2_max_unique": worst_t2, "n_layers": len(per_layer),
            "per_layer": per_layer}


def build_chat_probes(tokenizer: Any, cfg: Optional["PlusConfig"] = None) -> List[Dict[str, Any]]:
    """The 8 public generation probes (6 Phase-1 + 2 v3), rendered through the OFFICIAL
    Qwen3 chat template (add_generation_prompt=True) instead of raw
    User:/Assistant: text (the raw form caused repetition artifacts in
    Run 1). Scoring metadata is preserved for collapse_diagnostics.

    Fix 2 (v1 log [3/8]: the FP16 teacher itself failed 5/6):
    - The 4 strict JSON/tool probes run with enable_thinking=False:
      the template then emits an EMPTY <think></think> block, so the
      model answers directly instead of starting a <think> block
      whose prose pollutes the answer (skip_special_tokens does NOT
      strip <think> tags in this tokenizer — verified locally — so
      the think prose used to land in the scored answer and trigger
      schema_break, e.g. tool_weather at 18 tok with an empty answer).
    - reasoning_short keeps thinking but gets max_new_tokens=768
      (v1: 384 tokens were exhausted inside an unclosed <think> ->
      empty_output + thinking_burnout).
    - code_python runs with enable_thinking=False and 768 tokens.
    Each probe carries its own max_new_tokens / enable_thinking.
    """
    max_json = cfg.max_new_tokens if cfg is not None else 384
    max_reason = cfg.max_new_tokens_reasoning if cfg is not None else 768
    raw = build_generation_probes()
    # id -> (system text, user text, enable_thinking, max_new_tokens)
    chat_specs = {
        "tool_weather": ("You are a tool-calling assistant. Respond with ONLY a valid JSON object. No extra text.",
                         "What is the temperature in Berlin in Celsius? The tool is get_weather with arguments {\"city\": string, \"unit\": \"C\"|\"F\"}.",
                         False, max_json),
        "tool_db_query": ("You are a tool-calling assistant. Respond with ONLY a valid JSON object. No markdown.",
                          "Fetch 10 rows from the orders table. The tool is run_sql with arguments {\"table\": string, \"limit\": int}.",
                          False, max_json),
        "tool_ticket": ("You are a tool-calling assistant. Respond with ONLY a valid JSON object. No extra text.",
                        "File a high severity issue in repo core-api titled Memory leak in worker. The tool is open_issue with arguments {\"repo\": string, \"severity\": \"low\"|\"high\", \"title\": string}.",
                        False, max_json),
        "tool_math_json": ("Solve and respond ONLY with valid JSON {\"answer\": int, \"formula\": string}.",
                           "What is 17 * 24?",
                           False, max_json),
        "reasoning_short": ("Answer concisely in 2 sentences and stop.",
                            "If 3 machines make 3 widgets in 3 minutes, how long does it take 100 machines to make 100 widgets?",
                            True, max_reason),
        "code_python": ("Write a Python function and keep it concise.",
                        "Write a Python function `is_palindrome(s: str) -> bool` ignoring case and spaces.",
                        False, max_reason),
    }
    out: List[Dict[str, Any]] = []
    for probe in raw:
        sys_text, user_text, enable_thinking, max_tok = chat_specs[probe["id"]]
        messages = [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": user_text},
        ]
        kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if not enable_thinking:
            # Qwen3 template: emits an empty <think></think> block so
            # the model generates the answer directly (verified locally).
            kwargs["enable_thinking"] = False
        prompt = tokenizer.apply_chat_template(messages, **kwargs)
        out.append({**probe, "prompt": prompt, "enable_thinking": enable_thinking,
                    "max_new_tokens": max_tok})

    # v3: two extra probes (NOT in build_generation_probes, which lives
    # in the canonical experiment file). Both are scored with
    # collapse_diagnostics exactly like the original 6.
    # (a) tool_multiturn — a 3-turn tool-use conversation: the user
    # asks, the assistant (history) calls the tool, the user returns
    # the tool result, and the model must answer with JSON. Tests
    # multi-turn context + tool-result grounding + JSON discipline.
    # The history assistant turn is supplied, not generated, so only
    # the final answer is scored.
    mt_messages = [
        {"role": "system",
         "content": "You are a tool-calling assistant. Respond with ONLY a valid JSON object. No extra text."},
        {"role": "user",
         "content": "What is the temperature in Berlin in Celsius? The tool is get_weather with arguments {\"city\": string, \"unit\": \"C\"|\"F\"}."},
        {"role": "assistant",
         "content": "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Berlin\", \"unit\": \"C\"}}"},
        {"role": "user",
         "content": "Tool result: {\"temperature\": 18, \"unit\": \"C\"}. Now answer the original question with ONLY a valid JSON object {\"answer\": string}."},
    ]
    mt_prompt = tokenizer.apply_chat_template(
        mt_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    out.append({
        "id": "tool_multiturn",
        "suite_id": "bfcl_public_probe",
        "prompt": mt_prompt,
        "expect_json": True,
        "expected_tools": None,
        "required_fields": ("answer",),
        "enable_thinking": False,
        "max_new_tokens": 768,
    })
    # (b) stop_discipline — a prompt demanding a one-word answer after
    # which the model must emit EOS immediately. Tests over-generation
    # / failure to stop (a known low-bit failure mode). Scored on
    # repetition_loop / empty_output tags plus n_gen_tokens and
    # finish_reason ("stop" = stopped promptly, "length" = rambled to
    # the 256-token cap).
    sd_messages = [
        {"role": "system",
         "content": "Answer with exactly one word and then stop immediately. Do not add any other text."},
        {"role": "user", "content": "What is the capital of France?"},
    ]
    sd_prompt = tokenizer.apply_chat_template(
        sd_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    out.append({
        "id": "stop_discipline",
        "suite_id": "general_public_probe",
        "prompt": sd_prompt,
        "expect_json": False,
        "expected_tools": None,
        "required_fields": None,
        "enable_thinking": False,
        "max_new_tokens": 256,
    })
    return out


_THINK_BLOCK_STRIP_RE = None  # compiled lazily (see _strip_think_blocks)


def _strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> blocks (and any unclosed <think> tail)
    from a decoded generation. Used ONLY for the strict JSON/tool
    probes (thinking OFF): if the student still emits a think block,
    the JSON after it is what gets scored."""
    import re as _re
    global _THINK_BLOCK_STRIP_RE
    if _THINK_BLOCK_STRIP_RE is None:
        _THINK_BLOCK_STRIP_RE = _re.compile(r"<think>.*?</think>", _re.DOTALL | _re.IGNORECASE)
    text = _THINK_BLOCK_STRIP_RE.sub("", text)
    low = text.lower()
    idx = low.find("<think>")
    if idx != -1:
        text = text[:idx]
    return text.strip()


@torch.no_grad()
def evaluate_chat_generation(model: nn.Module, tokenizer: Any, cfg: PlusConfig,
                             tag: str) -> Dict[str, Any]:
    """Greedy generation on the 8 chat-templated probes, scored with
    collapse_diagnostics. Full raw outputs are kept for the report."""
    model.eval()
    dev = next(model.parameters()).device
    probes = build_chat_probes(tokenizer, cfg)
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    diag_results = []
    samples = []
    for probe in probes:
        max_tok = int(probe.get("max_new_tokens", cfg.max_new_tokens))
        enc = tokenizer(probe["prompt"], return_tensors="pt")
        input_ids = enc["input_ids"].to(dev)
        prompt_len = input_ids.shape[1]
        out_ids = model.generate(
            input_ids=input_ids, max_new_tokens=max_tok,
            do_sample=False, pad_token_id=pad_id, eos_token_id=eos_id)
        gen_ids = out_ids[0, prompt_len:]
        n_gen = int(gen_ids.numel())
        finish_reason = "length" if n_gen >= max_tok else "stop"
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        # Strict JSON/tool probes run with thinking OFF; if the model
        # still emits a think block, strip it so the JSON is scored.
        if not probe.get("enable_thinking", True):
            raw_text = _strip_think_blocks(raw_text)
        inp = ItemDiagnosticInput(
            suite_id=probe["suite_id"], raw_text=raw_text,
            finish_reason=finish_reason, thinking_budget=cfg.thinking_budget,
            expect_json=bool(probe.get("expect_json", False)),
            expected_tools=probe.get("expected_tools"),
            required_fields=probe.get("required_fields"))
        diag = diagnose_item(inp)
        diag_results.append(diag)
        samples.append({"id": probe["id"], "finish_reason": finish_reason,
                        "n_gen_tokens": n_gen, "tags": list(diag.tags),
                        "raw_text": raw_text})
        print(f"      [{tag}] gen {probe['id']}: {n_gen} tok, tags={list(diag.tags)}", flush=True)
        print(f"          raw[:200]: {raw_text[:200]!r}", flush=True)
    summary = summarize_job_diagnostics(diag_results)
    return {"summary": summary, "samples": samples}


# ---------------------------------------------------------------------------
# Teacher acceptance gate (v3)
# ---------------------------------------------------------------------------

ORIGINAL_PROBE_IDS = ("tool_weather", "tool_db_query", "tool_ticket",
                      "tool_math_json", "reasoning_short", "code_python")
NEW_PROBE_IDS = ("tool_multiturn", "stop_discipline")
GATE_TAGS = ("schema_break", "empty_output", "repetition_loop")


def teacher_gate_report(gen: Dict[str, Any]) -> Dict[str, Any]:
    """Teacher acceptance gate (v3): 0/8 total.

    The ORIGINAL 0/6 gate (the 6 Phase-1 probes) is NOT redefined: it
    is reported separately at 0/6, and the 2 new v3 probes
    (tool_multiturn, stop_discipline) are reported separately at 0/2.
    The combined gate is 0/8. Counts are per tag over the samples.
    """
    samples = gen.get("samples", [])

    def _count(ids) -> Dict[str, Any]:
        sel = [s for s in samples if s["id"] in ids]
        return {
            "n": len(sel),
            **{tag: sum(1 for s in sel if tag in s.get("tags", [])) for tag in GATE_TAGS},
            "per_probe": [{"id": s["id"], "tags": list(s.get("tags", [])),
                           "n_gen_tokens": s.get("n_gen_tokens"),
                           "finish_reason": s.get("finish_reason")} for s in sel],
        }

    orig = _count(set(ORIGINAL_PROBE_IDS))
    new = _count(set(NEW_PROBE_IDS))
    total_bad = sum(orig[t] + new[t] for t in GATE_TAGS)
    return {
        "gate": "0/8 total (original 6 at 0/6 + new 2 at 0/2)",
        "note": ("The original 0/6 teacher gate is unchanged; the 2 v3 probes are "
                 "additional and reported separately."),
        "original_6": orig,
        "new_2": new,
        "passed": bool(total_bad == 0 and orig["n"] == 6 and new["n"] == 2),
        "total_bad": total_bad,
    }


def render_plus_report(report: Dict[str, Any]) -> str:
    lines = [
        "# SDT+ Lightweight Recovery Report — `Qwen/Qwen3-1.7B`",
        "",
        f"- **Init:** Matrix + delta_kld + Fixed GPTQ | **Activations:** `int8_per_token` | **Group:** 128",
        f"- **Corpus:** {report['corpus']['n_sequences']} public sequences "
        f"(sources: {report['corpus']['sources']}), exact overlap vs eval/probes: "
        f"{report['corpus']['overlap']['hits']} (asserted 0)",
        f"- **Wall time:** {report['wall_min_total']:.1f} min | **Peak RAM:** "
        f"{report['peak_mem'].get('cpu_peak_gib', '?')} GiB | **Peak VRAM:** "
        f"{report['peak_mem'].get('cuda0_peak_gib', '?')} / {report['peak_mem'].get('cuda1_peak_gib', '?')} GiB",
        "",
        "## Side-by-side (KLD All / JSON / Long / p99 / Same Top-P / Top-5)",
        "",
        "| Config | Body BPW | KLD All | KLD JSON | KLD Long | KLD p99 | Same Top-P | Top-5 | Schema Break | Burnout | Rep Loop |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in report["table"]:
        ko = row["kld"]["overall"]
        kj = row["kld"]["by_slice"].get("json_tool", {}).get("kld_mean", float("nan"))
        kl = row["kld"]["by_slice"].get("long_ctx", {}).get("kld_mean", float("nan"))
        gen = row.get("generation", {}).get("summary", {}).get("tag_rates", {})
        sb = f"{gen.get('schema_break', 0.0)*100:.0f}%" if gen else "n/a"
        tb = f"{gen.get('thinking_burnout', 0.0)*100:.0f}%" if gen else "n/a"
        rl = f"{gen.get('repetition_loop', 0.0)*100:.0f}%" if gen else "n/a"
        lines.append(
            f"| `{row['label']}` | {row['bpw']['body_bpw']:.3f} | {ko['kld_mean']:.5f} | "
            f"{kj:.5f} | {kl:.5f} | {ko['kld_p99']:.5f} | {ko['same_top_p']:.4f} | "
            f"{ko['top5_match_rate']:.4f} | {sb} | {tb} | {rl} |")
    lines.extend(["", "## Strict Discreteness Invariant (audited before eval)", ""])
    for ratio, aud in report["discreteness"].items():
        lines.append(
            f"- **{ratio}**: passed={aud['passed']}, worst T1 max_unique="
            f"{aud['worst_t1_max_unique']}, worst T2 max_unique={aud['worst_t2_max_unique']}, "
            f"layers={aud['n_layers']}")
    lines.extend(["", "## Raw Generated JSON Outputs (Stage B, visual inspection)", ""])
    for ratio, outs in report["raw_json_outputs"].items():
        lines.append(f"### {ratio}")
        for oid, text in outs.items():
            lines.append(f"**{oid}:**")
            lines.append("```")
            lines.append(text)
            lines.append("```")
    lines.extend(["", "## Top 10 delta_kld Layers", ""])
    for rank, (name, sc) in enumerate(report["top_sensitive_layers"][:10], start=1):
        lines.append(f"{rank}. `{name}` — score `{sc:.6f}`")
    gate = report.get("teacher_gate")
    if gate:
        o6, n2 = gate["original_6"], gate["new_2"]
        lines.extend(["", "## Teacher Acceptance Gate (v3: 0/8 total)", "",
                      f"- **Gate:** {gate['gate']} — passed={gate['passed']}",
                      f"- **Note:** {gate['note']}",
                      f"- **Original 6:** schema_break={o6['schema_break']}/6, "
                      f"empty_output={o6['empty_output']}/6, repetition_loop={o6['repetition_loop']}/6",
                      f"- **New 2 (tool_multiturn, stop_discipline):** schema_break={n2['schema_break']}/2, "
                      f"empty_output={n2['empty_output']}/2, repetition_loop={n2['repetition_loop']}/2"])
        for s in n2.get("per_probe", []):
            lines.append(f"  - `{s['id']}`: {s['n_gen_tokens']} tok, finish={s['finish_reason']}, tags={s['tags']}")
    curve = report.get("ranking_curve")
    if curve:
        lines.extend(["", "## Surgical Ranking Curve (v3, measurement only)", "",
                      f"- **Total delta-KLD (100% T2 -> all T1):** {curve['total_delta_kld']:.5f}",
                      f"- **Elbow fraction (marginal gain per param <10% of initial):** {curve['elbow_fraction']}",
                      f"- **Elbow fraction (score <10% of top score):** {curve['elbow_fraction_by_score']}",
                      f"- **Fractions at 50/80/90% of total delta-KLD:** {curve['fraction_at_cumulative_kld']}"])
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# v3: multislice calibration ranking + marginal-gain curve
# ---------------------------------------------------------------------------

RANK_SLICE_WEIGHTS: Dict[str, float] = {"json_tool": 0.5, "general": 0.25, "long_ctx": 0.25}
RANK_CALIB_COUNTS: Dict[str, int] = {"json_tool": 3, "general": 3, "long_ctx": 2}


def blended_kld(by_slice: Dict[str, Dict[str, float]],
                weights: Optional[Dict[str, float]] = None) -> float:
    """Blend per-slice kld_mean values with RANK_SLICE_WEIGHTS
    (0.5 json_tool + 0.25 general + 0.25 long_ctx). Slices missing
    from by_slice are skipped and the weights renormalize over the
    slices present. Pure function (covered by self-test check 9)."""
    w = dict(RANK_SLICE_WEIGHTS if weights is None else weights)
    num = 0.0
    den = 0.0
    for name, weight in w.items():
        entry = by_slice.get(name)
        if entry is None:
            continue
        num += float(weight) * float(entry["kld_mean"])
        den += float(weight)
    if den <= 0.0:
        raise ValueError("blended_kld: no weighted slice present in by_slice")
    return num / den


def build_ranking_calibration_slices(eval_slices: Dict[str, List[str]],
                                     gen_probes: Sequence[Dict[str, Any]],
                                     seed: int = 42) -> Dict[str, List[str]]:
    """Ranking calibration texts for the v3 multislice ranking.

    Built ONLY from (a) the public inline calibration records
    (build_public_calibration_samples) and (b) small streamed sets
    from the SAME public sources as the recovery corpus (wikitext/c4
    general, hermes/glaive function-calling, python-code). NEVER from
    build_public_eval_kld_slices: the old ranking scored layers on
    the very slice it later reported (leakage). Counts mirror the
    held-out eval slices (3 general / 3 json_tool / 2 long_ctx) so
    the blend is comparable in size. Each streamed source failure
    falls back cleanly to the inline records (which alone cover all
    counts), so this works fully offline. Zero exact overlap vs the
    held-out eval slices and generation probes is asserted, and the
    fail-closed quarantine guard is run on the result.
    """
    inline = build_public_calibration_samples()
    pool: Dict[str, List[str]] = {"general": [], "json_tool": [], "long_ctx": []}
    for rec in inline:
        s = rec.get("slice")
        if s in pool:
            pool[s].append(rec["text"])
    # "code" records have no separate blend weight; they fold into general.
    for rec in inline:
        if rec.get("slice") == "code":
            pool["general"].append(rec["text"])

    streamed_general: List[str] = []
    streamed_json: List[str] = []
    for name, fn in (
        ("wikitext", lambda: _try_stream_texts("Salesforce/wikitext", "wikitext-2-raw-v1", "text", 8)),
        ("c4", lambda: _try_stream_texts("allenai/c4", "en", "text", 8)),
    ):
        try:
            got = fn()
            streamed_general.extend(got)
            print(f"      ranking calib: {name} -> {len(got)} texts")
        except Exception as exc:  # clean fallback per source
            print(f"      ranking calib: {name} FAILED ({type(exc).__name__}); using inline records")
    for name, fn in (
        ("hermes-fc", lambda: _try_hermes_function_calling_texts(4)),
        ("glaive-fc", lambda: _try_function_calling_texts(4)),
    ):
        try:
            got = fn()
            streamed_json.extend(got)
            print(f"      ranking calib: {name} -> {len(got)} texts")
        except Exception as exc:  # clean fallback per source
            print(f"      ranking calib: {name} FAILED ({type(exc).__name__}); using inline records")

    def _dedup(texts: Sequence[str]) -> List[str]:
        seen, out = set(), []
        for t in texts:
            k = _norm_text(t)
            if k and k not in seen:
                seen.add(k)
                out.append(t)
        return out

    # long_ctx: the longest streamed general texts (length, not topic,
    # is what makes a long-context probe); inline long_ctx records
    # backfill if the streams are short or empty.
    long_pool = _dedup(sorted(streamed_general, key=len, reverse=True)[:4] + pool["long_ctx"])
    long_slice = [t for t in long_pool if len(t) >= 1500] or long_pool
    long_slice = long_slice[:RANK_CALIB_COUNTS["long_ctx"]]
    long_keys = {_norm_text(t) for t in long_slice}
    general_slice = _dedup(streamed_general + pool["general"])
    general_slice = [t for t in general_slice if _norm_text(t) not in long_keys]
    general_slice = general_slice[:RANK_CALIB_COUNTS["general"]]
    json_slice = _dedup(streamed_json + pool["json_tool"])
    json_slice = json_slice[:RANK_CALIB_COUNTS["json_tool"]]

    slices = {"general": general_slice, "json_tool": json_slice, "long_ctx": long_slice}
    for name, want in RANK_CALIB_COUNTS.items():
        assert len(slices[name]) == want, (
            f"ranking calib slice {name}: got {len(slices[name])}, want {want}")
    flat = [t for texts in slices.values() for t in texts]
    overlap = assert_zero_overlap(flat, eval_slices, gen_probes)
    assert_public_calibration_records(
        [{"text": t} for t in flat], source_name="ranking_calibration")
    print(f"      ranking calib OK: {len(flat)} texts "
          f"(general {len(general_slice)} / json_tool {len(json_slice)} / "
          f"long_ctx {len(long_slice)}), overlap hits={overlap['hits']}", flush=True)
    return slices


def rank_layers_by_delta_kld_multislice(
    model: nn.Module,
    calib_cache: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]],
    t1_bank: Dict[str, torch.Tensor],
    t2_bank: Dict[str, torch.Tensor],
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """v3 multislice delta-KLD ranking. Mirrors rank_layers_by_delta_kld
    (same downgrade loop: start at 100% T2, downgrade one layer at a
    time to T1, exact delta-KLD) but scores each layer by a BLENDED
    KLD over the calibration cache slices (0.5 json_tool + 0.25
    general + 0.25 long_ctx) instead of the json_tool held-out eval
    slice alone. Returns the same Dict[str, float] shape so the plan
    builder works unchanged."""
    full_t2_plan = {k: {"kind": "t2"} for k in t2_bank}
    apply_plan_to_model(model, full_t2_plan, t1_bank, t2_bank)
    base = blended_kld(evaluate_kld_metrics(model, calib_cache)["by_slice"], weights)
    print(f"  [delta-KLD Ranking multislice] 100% T2 blended KLD = {base:.5f} "
          f"across {len(t2_bank)} layers (weights {weights or RANK_SLICE_WEIGHTS})")
    scores: Dict[str, float] = {}
    for idx, name in enumerate(t2_bank.keys(), start=1):
        mod = get_module_by_name(model, name)
        dev, dtype = mod.weight.device, mod.weight.dtype
        mod.weight.copy_(t1_bank[name].to(device=dev, dtype=dtype))
        kld_down = blended_kld(evaluate_kld_metrics(model, calib_cache)["by_slice"], weights)
        scores[name] = max(0.0, kld_down - base)
        mod.weight.copy_(t2_bank[name].to(device=dev, dtype=dtype))
        if idx % 20 == 0 or idx == len(t2_bank):
            print(f"  [delta-KLD Ranking multislice] {idx}/{len(t2_bank)} layers probed")
    return scores


def ranking_curve(layer_scores: Dict[str, float],
                  layer_shapes: Dict[str, Tuple[int, int]]) -> Dict[str, Any]:
    """Marginal-gain curve for the surgical plan (v3, measurement only).

    Layers sorted by delta-KLD score (descending); cumulative
    delta-KLD vs upgraded body-parameter fraction. The elbow is the
    first fraction where the marginal gain falls below 10% of the
    initial marginal gain — reported both as gain per body parameter
    (the budget-constrained view: KLD saved per parameter spent) and
    as raw score (gain per layer). Also reports the upgraded fractions
    at which 50/80/90% of the total delta-KLD is captured. Pure
    function — no model, no GPU (covered by self-test check 9).
    Scores are leave-one-out delta-KLD from 100% T2, so the curve is
    a first-order (greedy) approximation, not an exact re-evaluation
    at each fraction.
    """
    total_body = sum(int(o) * int(i) for o, i in layer_shapes.values())
    scored = sorted(
        ((float(layer_scores[k]), k) for k in layer_scores if k in layer_shapes),
        key=lambda kv: kv[0], reverse=True)
    curve: List[Dict[str, Any]] = []
    cum_kld = 0.0
    cum_params = 0
    initial_marginal: Optional[float] = None
    initial_score = scored[0][0] if scored else 0.0
    elbow_fraction: Optional[float] = None
    elbow_fraction_by_score: Optional[float] = None
    for score, name in scored:
        params = int(layer_shapes[name][0]) * int(layer_shapes[name][1])
        cum_params += params
        cum_kld += score
        marginal = score / max(1, params)
        if initial_marginal is None:
            initial_marginal = marginal
        frac = cum_params / total_body if total_body else 0.0
        if elbow_fraction is None and initial_marginal and marginal < 0.10 * initial_marginal:
            elbow_fraction = frac
        if elbow_fraction_by_score is None and initial_score and score < 0.10 * initial_score:
            elbow_fraction_by_score = frac
        curve.append({"layer": name, "fraction": round(frac, 6),
                      "cumulative_delta_kld": round(cum_kld, 6),
                      "marginal_gain_per_param": marginal})
    total_kld = cum_kld
    frac_at: Dict[str, Optional[float]] = {}
    for pct in (0.5, 0.8, 0.9):
        target = pct * total_kld
        frac_at[f"{int(pct * 100)}%"] = next(
            (c["fraction"] for c in curve if c["cumulative_delta_kld"] >= target), None)
    return {
        "weights_note": ("scores are leave-one-out delta-KLD from 100% T2; "
                         "curve is a first-order (greedy) approximation"),
        "total_body_params": total_body,
        "total_delta_kld": round(total_kld, 6),
        "elbow_fraction": elbow_fraction,
        "elbow_fraction_by_score": elbow_fraction_by_score,
        "elbow_marginal_ratio": 0.10,
        "fraction_at_cumulative_kld": frac_at,
        "curve": curve,
    }


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def _sdt_cfg(cfg: PlusConfig) -> SDTConfig:
    return SDTConfig(
        model_id=cfg.model_id, dtype=cfg.dtype, group_size=cfg.group_size,
        mode=cfg.mode, granularity=cfg.granularity, act_quant=cfg.act_quant,
        use_hessian_grid=cfg.use_hessian_grid, n_threshold_grid=cfg.n_threshold_grid,
        use_swiglu_smooth=False, use_gptq_diffusion=cfg.use_gptq_diffusion,
        gptq_damp_ratio=cfg.gptq_damp_ratio, use_row_bias=cfg.use_row_bias,
        use_critical_token_weights=True, critical_token_weight=8.0,
        alpha2_ratio_min=cfg.alpha2_ratio_min, alpha2_ratio_max=cfg.alpha2_ratio_max,
        joint_iters=cfg.joint_iters, sensitivity_method=cfg.sensitivity_method,
        kv_sensitivity_boost=cfg.kv_sensitivity_boost, seed=cfg.seed,
        output_dir=cfg.output_dir,
        # SDT+ never uses the Equal-BPW INT4 bank (v1 computed it for
        # nothing: +2.8 GB peak CPU RAM). The comparison target is the
        # relayed Run 2C-Fixed PTQ table, re-measured in-session below.
        run_int4_equal_bpw_baseline=False,
    )


def run_recovery(cfg: PlusConfig) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)
    s_cfg = _sdt_cfg(cfg)

    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dev_student = torch.device("cuda:0" if n_gpu >= 1 else "cpu")
    dev_teacher = torch.device("cuda:1" if n_gpu >= 2 else dev_student)
    print(f"[setup] GPUs={n_gpu} student={dev_student} teacher={dev_teacher}", flush=True)

    print(f"[1/8] Loading tokenizer + FP16 teacher ({cfg.model_id})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=True)
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[2/8] Loading FP16 teacher + student base...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        cfg.model_id, torch_dtype=torch.float16, trust_remote_code=True).to(dev_teacher)
    teacher.eval()
    student = AutoModelForCausalLM.from_pretrained(
        cfg.model_id, torch_dtype=torch.float16, trust_remote_code=True).to(dev_student)
    student.eval()
    total_params = sum(p.numel() for p in student.parameters())
    target_layers = discover_target_linear_layers(student)
    layer_shapes = {k: (m.out_features, m.in_features) for k, m in target_layers.items()}
    print(f"      Total params: {total_params/1e6:.1f}M | target layers: {len(target_layers)}", flush=True)

    calib_samples = build_public_calibration_samples()
    eval_slices = build_public_eval_kld_slices()
    gen_probes = build_generation_probes()

    print("[3/8] Caching FP16 teacher reference logits (held-out slices)...", flush=True)
    with torch.no_grad():
        ref_cache = collect_reference_logits(teacher, tokenizer, eval_slices, max_len=512)
    print("      Running FP16 teacher chat-generation probes...", flush=True)
    fp_gen = evaluate_chat_generation(teacher, tokenizer, cfg, "FP16-teacher")
    teacher_gate = teacher_gate_report(fp_gen)
    print(f"      Teacher gate (v3: {teacher_gate['gate']}): passed={teacher_gate['passed']}, "
          f"total_bad={teacher_gate['total_bad']} "
          f"(orig6 bad={sum(teacher_gate['original_6'][t] for t in GATE_TAGS)}, "
          f"new2 bad={sum(teacher_gate['new_2'][t] for t in GATE_TAGS)})", flush=True)
    with torch.no_grad():
        fp_kld = evaluate_kld_metrics(teacher, ref_cache)

    print("[4/8] Calibration pass (critical-token-weighted Hessians + full H for GPTQ)...", flush=True)
    with torch.no_grad():
        stats = collect_calibration_stats(student, tokenizer, target_layers, calib_samples, s_cfg)
    fp_weights = {name: mod.weight.detach().cpu().clone() for name, mod in target_layers.items()}

    # Wrap for ranking, then restore the plain nn.Linear modules.
    orig_modules = {name: mod for name, mod in target_layers.items()}
    for name, mod in target_layers.items():
        wrapper = QuantizedLinearWrapper(mod, act_quant=cfg.act_quant).to(mod.weight.device)
        set_module_by_name(student, name, wrapper)
    print("[5/8] Precomputing Fixed-GPTQ T1/T2 CODE banks (exact codes + scales)...", flush=True)
    code_banks = precompute_gptq_code_banks(fp_weights, stats, s_cfg, dev_student)
    # Ranking helpers only ever touch one layer at a time: lazy FP16
    # views avoid materializing both FP16 banks (~5.6 GB CPU) at once.
    lazy_t1 = LazyQBank(code_banks["t1"], "t1", cfg.group_size)
    lazy_t2 = LazyQBank(code_banks["t2"], "t2", cfg.group_size)
    print("[6/8] delta_kld sensitivity ranking...", flush=True)
    layer_scores, row_scores = compute_layer_and_row_sensitivities(
        fp_weights, lazy_t1, lazy_t2, stats, s_cfg)
    if cfg.ranking == "multislice":
        # v3 (default): blended KLD on a CALIBRATION cache (public
        # records + streamed public texts), never on the held-out eval
        # slices the numbers are later reported on.
        print("      ranking=multislice: building calibration cache...", flush=True)
        rank_slices = build_ranking_calibration_slices(eval_slices, gen_probes, seed=cfg.seed)
        with torch.no_grad():
            rank_cache = collect_reference_logits(teacher, tokenizer, rank_slices, max_len=512)
        layer_scores = rank_layers_by_delta_kld_multislice(
            student, rank_cache, lazy_t1, lazy_t2)
        del rank_cache
        gc.collect()
    else:
        # --ranking json: the exact v2 behavior (rank on the json_tool
        # held-out eval slice). Kept for comparability only.
        layer_scores = rank_layers_by_delta_kld(student, ref_cache, lazy_t1, lazy_t2)
    del lazy_t1, lazy_t2
    gc.collect()
    ranked = sorted(layer_scores.items(), key=lambda kv: kv[1], reverse=True)
    print("      Top 5 delta_kld layers:", flush=True)
    for nm, sc in ranked[:5]:
        print(f"        - {nm}: {sc:.6f}", flush=True)
    ranking_curve_info = ranking_curve(layer_scores, layer_shapes)
    print(f"      Ranking curve (v3, measurement only): total delta-KLD="
          f"{ranking_curve_info['total_delta_kld']:.5f}; "
          f"elbow fraction (per-param)={ranking_curve_info['elbow_fraction']}; "
          f"elbow fraction (by score)={ranking_curve_info['elbow_fraction_by_score']}; "
          f"fractions at 50/80/90% cum KLD="
          f"{ranking_curve_info['fraction_at_cumulative_kld']}", flush=True)
    for name, mod in orig_modules.items():
        set_module_by_name(student, name, mod)
    del stats.full_h
    gc.collect()

    print("[7/8] Building recovery corpus + zero-overlap assertion...", flush=True)
    corpus, corpus_sources = build_recovery_corpus(n=cfg.n_corpus, seed=cfg.seed)
    overlap = assert_zero_overlap(corpus, eval_slices, gen_probes)
    assert_public_calibration_records(
        [{"text": t} for t in corpus], source_name="recovery_corpus")
    n_fallback = int(corpus_sources.get("builtin-fallback", 0))
    print(f"      corpus OK: {len(corpus)} seqs, overlap hits={overlap['hits']}, "
          f"builtin-fallback {n_fallback}/{len(corpus)} "
          f"({100.0 * n_fallback / max(1, len(corpus)):.1f}%, target <20%)", flush=True)
    assert n_fallback < 0.20 * len(corpus), (
        f"builtin fallback {n_fallback}/{len(corpus)} exceeds the <20% target")
    corpus_info = {"n_sequences": len(corpus), "seq_len": cfg.seq_len,
                   "overlap": overlap, "sources": corpus_sources}

    table: List[Dict[str, Any]] = [{
        "label": "FP16 teacher (ref)", "family": "fp16",
        "bpw": {"body_bpw": 16.0, "total_bpw": 16.0},
        "kld": fp_kld, "generation": fp_gen,
    }]
    discreteness: Dict[str, Any] = {}
    raw_json_outputs: Dict[str, Any] = {
        # FP16 reference raw outputs beside the Stage B ones (Fix 2:
        # the baseline must be visibly clean in the report).
        "FP16 teacher (ref)": {
            s["id"]: s["raw_text"]
            for s in fp_gen["samples"]
            if s["id"] in ("tool_weather", "tool_math_json")
        },
    }
    stage_stats: Dict[str, Any] = {}

    # RMSNorm snapshot: Stage A trains norms and Stage B trains block
    # norms; every fresh_wrap() MUST restore the exact PTQ-init norms
    # or the next stage/ratio silently starts from trained norms.
    norm_snapshot = {
        name: mod.weight.detach().cpu().clone()
        for name, mod in student.named_modules()
        if mod.__class__.__name__ in ("Qwen3RMSNorm", "RMSNorm")
        and hasattr(mod, "weight") and mod.weight is not None
    }

    for ratio in cfg.t2_ratios:
        pct = int(round(ratio * 100))
        print(f"\n===== Ratio {pct}% T2 =====", flush=True)
        plan = build_surgical_plan(layer_shapes, layer_scores, row_scores,
                                   target_upgrade_fraction=ratio,
                                   granularity=cfg.granularity, upgraded_kind="t2")
        bpw = compute_bpw_metrics(total_params, layer_shapes, plan,
                                  group_size=cfg.group_size,
                                  use_row_bias=cfg.use_row_bias, embed_bpw=6.5)
        print(f"      body BPW={bpw['body_bpw']:.3f} total BPW={bpw['total_bpw']:.3f}", flush=True)

        def fresh_wrap() -> Dict[str, SDTPlusLinear]:
            for name, mod in orig_modules.items():
                set_module_by_name(student, name, mod)
            # Restore the exact PTQ-init RMSNorm weights (see snapshot).
            for nname, w_cpu in norm_snapshot.items():
                nmod = get_module_by_name(student, nname)
                nmod.weight.copy_(w_cpu.to(nmod.weight.device, nmod.weight.dtype))
            return wrap_student(student, plan, code_banks, cfg)

        def eval_and_row(label: str, family: str) -> Dict[str, Any]:
            aud = audit_student_discreteness(student, plan, cfg.group_size)
            with torch.no_grad():
                kld = evaluate_kld_metrics(student, ref_cache)
            gen = evaluate_chat_generation(student, tokenizer, cfg, label)
            row = {"label": label, "family": family, "target_ratio": ratio,
                   "bpw": bpw, "kld": kld, "generation": gen}
            table.append(row)
            print(f"      [{label}] KLD={kld['overall']['kld_mean']:.5f} "
                  f"(JSON={kld['by_slice']['json_tool']['kld_mean']:.5f}) "
                  f"same_top_p={kld['overall']['same_top_p']:.4f}", flush=True)
            return {"audit": aud, "row": row}

        def save_checkpoint(tag: str) -> None:
            ckpt = {"plus_layers": {}, "norms": {}}
            for name, mod in student.named_modules():
                if isinstance(mod, SDTPlusLinear):
                    ckpt["plus_layers"][name] = {k: v.detach().cpu() for k, v in mod.state_dict().items()}
                elif mod.__class__.__name__ in ("Qwen3RMSNorm", "RMSNorm") and hasattr(mod, "weight"):
                    if mod.weight is not None:
                        ckpt["norms"][name] = mod.weight.detach().cpu()
            path = Path(cfg.output_dir) / f"ckpt_{pct}pct_{tag}.pt"
            torch.save(ckpt, path)
            print(f"      checkpoint saved: {path}", flush=True)

        # PTQ baseline (re-measured in-session, same eval path).
        fresh_wrap()
        ptq = eval_and_row(f"PTQ {pct}% T2 (2C-Fixed, re-measured)", "ptq")
        discreteness[f"{pct}% T2 PTQ"] = ptq["audit"]

        if cfg.stages in ("a", "both"):
            fresh_wrap()
            st_a = run_stage_a(student, teacher, tokenizer, corpus, cfg,
                               cfg.steps_a, cfg.lr_scales, cfg.lr_norms, f"StageA-{pct}pct")
            stage_stats[f"stageA_{pct}pct"] = st_a
            res_a = eval_and_row(f"SDT+ Stage A {pct}% T2", "stage_a")
            discreteness[f"{pct}% T2 Stage A"] = res_a["audit"]
            save_checkpoint("stageA")

        if cfg.stages in ("b", "both"):
            fresh_wrap()
            t_b0 = time.time()
            block_stats = []
            for li in range(len(student.model.layers)):
                block_stats.append(train_one_block(
                    student, teacher, li, tokenizer, corpus, cfg, fp_weights))
            st_b = {"tag": f"StageB-{pct}pct", "steps_per_block": cfg.steps_per_block,
                    "wall_min": round((time.time() - t_b0) / 60, 2),
                    "blocks": block_stats, **peak_mem_gib()}
            stage_stats[f"stageB_{pct}pct"] = st_b
            polish = run_stage_a(student, teacher, tokenizer, corpus, cfg,
                                 cfg.steps_polish, cfg.lr_scales, cfg.lr_norms,
                                 f"StageB-polish-{pct}pct")
            stage_stats[f"stageB_polish_{pct}pct"] = polish
            res_b = eval_and_row(f"SDT+ Stage B {pct}% T2", "stage_b")
            discreteness[f"{pct}% T2 Stage B"] = res_b["audit"]
            save_checkpoint("stageB")
            raw_json_outputs[f"{pct}% T2 Stage B"] = {
                s["id"]: s["raw_text"]
                for s in res_b["row"]["generation"]["samples"]
                if s["id"] in ("tool_weather", "tool_math_json")
            }

    report = {
        "schema_version": "sdt_plus_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "has_external_collapse_diagnostics": HAS_EXTERNAL_COLLAPSE_DIAG,
        "config": asdict(cfg),
        "ranking": cfg.ranking,
        "ranking_curve": ranking_curve_info,
        "teacher_gate": teacher_gate,
        "corpus": corpus_info,
        "top_sensitive_layers": [[k, round(v, 6)] for k, v in ranked[:10]],
        "table": table,
        "discreteness": discreteness,
        "raw_json_outputs": raw_json_outputs,
        "stage_stats": stage_stats,
        "wall_min_total": round((time.time() - t_start) / 60, 2),
        "peak_mem": peak_mem_gib(),
    }
    json_path = Path(cfg.output_dir) / "sdt_plus_results.json"
    md_path = Path(cfg.output_dir) / "sdt_plus_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_plus_report(report), encoding="utf-8")
    print(f"\nDone! Total wall {report['wall_min_total']:.1f} min", flush=True)
    print(f"Saved: {json_path} and {md_path}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Built-in Self-Test (CPU, no model/dataset download)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    torch.manual_seed(0)
    print("SDT+ self-test (CPU, torch-only)...")

    # 1. gptq_block_codes == gptq_block_diffuse: the codes the GPTQ loop
    #    itself snapped must reproduce its Q exactly (no reverse
    #    engineering from a dequantized tensor).
    for kind in ("t1", "t2"):
        w = torch.randn(8, 256)
        a = torch.randn(256, 256)
        h = a @ a.T + 0.5 * torch.eye(256)
        entry = gptq_block_codes(w, h, kind=kind, group_size=128)
        q_ref = gptq_block_diffuse(w, h, kind=kind, group_size=128)
        max_diff = float((entry["q"] - q_ref).abs().max().item())
        assert max_diff < 1e-4, f"{kind} codes vs GPTQ Q diff {max_diff:.2e}"
        recon = reconstruct_from_codes(entry["code1"], entry["code2"],
                                       entry["alpha1"], entry["alpha2"],
                                       entry["row_bias"], 128)
        assert float((recon - q_ref).abs().max().item()) < 1e-4, \
            f"{kind} stored-code recon vs GPTQ Q"
        st = discreteness_stats(entry["q"], entry["row_bias"], 128)
        lim = 3 if kind == "t1" else 9
        assert st["max_unique_per_group"] <= lim and st["finite"], \
            f"{kind} discreteness {st}"
        print(f"  [1] gptq_block_codes {kind}: codes==GPTQ Q "
              f"(max_diff={max_diff:.2e}), max_uniq={st['max_unique_per_group']} OK")

    # 2. Unused-level T2 groups + dead input channel: the v1 crash case.
    #    Groups populating only 1-2 of the 9 levels, and a Hessian with
    #    a zero diagonal entry (dead channel).
    w2 = torch.zeros(8, 256)
    w2[0, :128] = 0.0                            # only the 0 level
    w2[1, :128] = 0.5                            # only {0, +a1}
    w2[2, :128] = torch.linspace(-1, 1, 128)     # few levels only
    w2[3:, :] = torch.randn(5, 256) * 0.3
    h2 = torch.eye(256) * 2.0
    h2[7, 7] = 0.0                               # dead input channel 7
    entry2 = gptq_block_codes(w2, h2, kind="t2", group_size=128)
    assert bool(entry2["dead_mask"][7].item()), "dead channel 7 not detected"
    assert int(entry2["code1"][:, 7].abs().sum()) == 0 \
        and int(entry2["code2"][:, 7].abs().sum()) == 0, \
        "dead channel codes must be 0"
    q_ref2 = gptq_block_diffuse(w2, h2, kind="t2", group_size=128)
    live = ~entry2["dead_mask"]
    assert float((entry2["q"][:, live] - q_ref2[:, live]).abs().max().item()) < 1e-4, \
        "unused-level/dead recon mismatch vs GPTQ Q"
    # Same masking as the audit: a dead column's Q is 0, so Q-beta is
    # -beta there — count it as the 0 level, not as a 10th value.
    q2_masked = entry2["q"].clone()
    q2_masked[:, entry2["dead_mask"]] = entry2["row_bias"]
    st2 = discreteness_stats(q2_masked, entry2["row_bias"], 128)
    assert st2["max_unique_per_group"] <= 9, f"unused-level discreteness {st2}"
    print(f"  [2] unused-level T2 + dead column OK (dead=1 ch, "
          f"max_uniq={st2['max_unique_per_group']}, recon < 1e-4)")

    # 3. STE forward/backward + SDTPlusLinear.from_codes round-trip.
    w3 = torch.randn(8, 256)
    a3 = torch.randn(256, 256)
    h3 = a3 @ a3.T + 0.5 * torch.eye(256)
    entry3 = gptq_block_codes(w3, h3, kind="t2", group_size=128)
    ste = STELinear(w3, "t2", entry3["alpha1"], entry3["alpha2"],
                    entry3["row_bias"], group_size=128)
    x = torch.randn(4, 256)
    y = ste(x)
    wq = ste.snapped_weight()
    # NOTE: STELinear applies the int8_per_token activation fake-quant,
    # so the reference linear must use the same quantized activations.
    xq = QuantizedLinearWrapper._quant_act_int8_per_token(x)
    assert torch.allclose(y, F.linear(xq, wq), atol=1e-5), "STE forward != snapped forward"
    loss = y.sum()
    loss.backward()
    assert ste.latent.grad is not None and torch.isfinite(ste.latent.grad).all(), "STE latent grad missing"
    assert ste.raw_a1.grad is not None and torch.isfinite(ste.raw_a1.grad).all(), "STE alpha grad missing"
    assert float(ste.latent.grad.abs().max()) > 0, "STE latent grad is zero"
    print("  [3] STE forward/backward OK (latent + alpha grads flow)")
    for kind, max_u in (("t1", 3), ("t2", 9)):
        w_raw = torch.randn(16, 256)
        a_r = torch.randn(256, 256)
        h_r = a_r @ a_r.T + 0.5 * torch.eye(256)
        entry_r = gptq_block_codes(w_raw, h_r, kind=kind, group_size=128)
        plus = SDTPlusLinear.from_codes(entry_r, kind, PlusConfig(group_size=128))
        q = plus.weight_matrix()
        st = discreteness_stats(q, plus.row_bias.detach(), 128)
        assert st["max_unique_per_group"] <= max_u, f"{kind} discreteness {st}"
        frac_key = "frac_groups_le3" if kind == "t1" else "frac_groups_le9"
        assert st[frac_key] == 1.0, f"{kind} frac {st}"
        assert st["finite"], f"{kind} non-finite"
        q_ref_r = gptq_block_diffuse(w_raw, h_r, kind=kind, group_size=128)
        assert float((q.detach() - q_ref_r).abs().max()) < 1e-4, f"{kind} from_codes recon drift"
        if kind == "t2":
            a1, a2 = plus.alphas()
            ratio = (a2 / a1.clamp_min(1e-8))
            assert bool(((ratio >= 0.25) & (ratio <= 0.44)).all()), "ratio clamp violated"
        print(f"  [3] SDTPlusLinear.from_codes {kind}: max_uniq={st['max_unique_per_group']} "
              f"frac={st[frac_key]} recon < 1e-4 OK")

    # 4. LazyQBank: on-demand FP16 reconstruction matches the direct one.
    lazy = LazyQBank({"layer0": entry3}, "t2", 128)
    assert "layer0" in lazy and len(lazy) == 1 and list(lazy.keys()) == ["layer0"]
    q_lazy = lazy["layer0"]
    q_direct = reconstruct_from_codes(entry3["code1"], entry3["code2"],
                                      entry3["alpha1"], entry3["alpha2"],
                                      entry3["row_bias"], 128).to(torch.float16)
    assert torch.equal(q_lazy, q_direct), "LazyQBank reconstruction mismatch"
    assert torch.equal(lazy["layer0"], q_lazy), "LazyQBank cache mismatch"
    print("  [4] LazyQBank OK (on-demand FP16 reconstruction == direct)")

    # 5. Forward KL: identical distributions -> ~0; shifted -> > 0.
    torch.manual_seed(1)
    logits_t = torch.randn(2, 16, 50)
    log_p_t = F.log_softmax(logits_t, dim=-1)
    w_tok = torch.ones(2, 16)
    kl_same = forward_kl_loss(logits_t, log_p_t, w_tok)
    assert float(kl_same) < 1e-4, f"KL(identical)={float(kl_same)}"
    kl_shift = forward_kl_loss(logits_t + 0.5 * torch.randn_like(logits_t), log_p_t, w_tok)
    assert float(kl_shift) > 0.01, f"KL(shifted)={float(kl_shift)}"
    print(f"  [5] forward KL OK (identical={float(kl_same):.2e}, shifted={float(kl_shift):.4f})")

    # 6. Overlap assertion: planted eval text must fire; clean must pass.
    eval_slices = build_public_eval_kld_slices()
    gen_probes = build_generation_probes()
    clean, _src = build_recovery_corpus(n=8, force_fallback=True)
    assert_zero_overlap(clean, eval_slices, gen_probes)
    bad = clean + [eval_slices["general"][0]]
    try:
        assert_zero_overlap(bad, eval_slices, gen_probes)
        raise AssertionError("overlap assertion did NOT fire on planted text")
    except AssertionError as exc:
        assert "OVERLAP VIOLATION" in str(exc)
    print("  [6] zero-overlap assertion OK (fires on planted text, passes clean)")

    # 7. Corpus fallback builds >= 128 sequences with no network.
    fb, _src2 = build_recovery_corpus(n=128, force_fallback=True)
    assert len(fb) == 128, f"fallback corpus size {len(fb)}"
    assert_zero_overlap(fb, eval_slices, gen_probes)
    print("  [7] builtin fallback corpus OK (128 seqs, zero overlap)")

    # 8. Block-trainer smoke test on a tiny fake decoder-like block.
    class FakeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(32, 32)
            self.norm = nn.LayerNorm(32)
        def forward(self, hidden, attention_mask=None, position_ids=None,
                    position_embeddings=None):
            return self.norm(self.lin(hidden) + hidden)
    fake = FakeBlock()
    x0 = torch.randn(4, 16, 32)
    with torch.no_grad():
        y0 = fake(x0)
    opt = torch.optim.AdamW(fake.parameters(), lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        loss = F.mse_loss(fake(x0), y0)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss).item(), "fake block training diverged"
    print("  [8] block-trainer smoke test OK")

    # 9. v3 pure helpers: blended KLD, ranking curve, weighted MSE.
    assert abs(sum(RANK_SLICE_WEIGHTS.values()) - 1.0) < 1e-9, \
        "rank weights must sum to 1"
    by_slice = {"json_tool": {"kld_mean": 2.0}, "general": {"kld_mean": 4.0},
                "long_ctx": {"kld_mean": 6.0}}
    expect_blend = 0.5 * 2.0 + 0.25 * 4.0 + 0.25 * 6.0
    assert abs(blended_kld(by_slice) - expect_blend) < 1e-9, \
        f"blended_kld weights: got {blended_kld(by_slice)}, want {expect_blend}"
    assert abs(blended_kld({"json_tool": {"kld_mean": 2.0}}) - 2.0) < 1e-9, \
        "blended_kld must renormalize over the slices present"
    try:
        blended_kld({})
        raise AssertionError("blended_kld did NOT raise on empty input")
    except ValueError:
        pass
    curve = ranking_curve({"l1": 10.0, "l2": 1.0, "l3": 0.1},
                          {"l1": (10, 10), "l2": (10, 10), "l3": (10, 10)})
    assert curve["total_body_params"] == 300 and abs(curve["total_delta_kld"] - 11.1) < 1e-9, \
        f"ranking curve totals {curve}"
    assert curve["curve"][-1]["fraction"] == 1.0, "curve must end at fraction 1.0"
    assert curve["elbow_fraction"] is not None and curve["elbow_fraction_by_score"] is not None, \
        f"elbows must be found on this toy curve: {curve}"
    assert curve["fraction_at_cumulative_kld"]["50%"] is not None, "50% fraction missing"
    yh = torch.randn(2, 3, 4)
    y0 = torch.randn(2, 3, 4)
    assert torch.allclose(_weighted_mse(yh, y0, torch.ones(2, 3)), F.mse_loss(yh, y0)), \
        "weighted MSE with unit weights must equal plain MSE"
    w2 = torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    wm = _weighted_mse(yh, y0, w2)
    assert torch.isfinite(wm) and float(wm) >= 0.0, "weighted MSE must be finite >= 0"
    # Mean of w2 is 1/3, so after renormalization the single boosted
    # token carries weight 6.0; the .mean() over 2*3*4=24 elements then
    # cancels the 6.0, leaving exactly that token's mean squared error.
    expect_wm = float(((yh[0, 0] - y0[0, 0]) ** 2).mean())
    assert abs(float(wm) - expect_wm) < 1e-5, \
        f"weighted MSE renormalization: got {float(wm)}, want {expect_wm}"
    print("  [9] v3 helpers OK (blended_kld weights/renormalization, ranking curve "
          "totals + elbows, weighted MSE == plain MSE at unit weights)")

    print("ALL SDT+ SELF-TESTS PASSED SUCCESSFULLY.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SDT+ lightweight recovery (Qwen3-1.7B, 2xT4)")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--t2-ratios", default="0.50,0.75")
    p.add_argument("--output-dir", default="sdt_outputs/sdt_plus_recovery")
    p.add_argument("--stages", default="both", choices=["a", "b", "both"])
    p.add_argument("--steps-a", type=int, default=200)
    p.add_argument("--steps-polish", type=int, default=100)
    p.add_argument("--steps-per-block", type=int, default=120)
    p.add_argument("--n-corpus", type=int, default=192)
    p.add_argument("--capture-seqs", type=int, default=24)
    p.add_argument("--batch-a", type=int, default=4)
    p.add_argument("--batch-block", type=int, default=4)
    p.add_argument("--ranking", default="multislice", choices=["json", "multislice"],
                   help="v3: multislice (blended-KLD ranking on a calibration cache, default) "
                        "or json (v2 behavior: rank on the json_tool held-out eval slice)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    cfg = PlusConfig(
        model_id=args.model,
        t2_ratios=tuple(float(x) for x in args.t2_ratios.split(",")),
        output_dir=args.output_dir, stages=args.stages,
        steps_a=args.steps_a, steps_polish=args.steps_polish,
        steps_per_block=args.steps_per_block, n_corpus=args.n_corpus,
        capture_seqs=args.capture_seqs, batch_a=args.batch_a,
        batch_block=args.batch_block, seed=args.seed, ranking=args.ranking,
    )
    try:
        run_recovery(cfg)
    except Exception:
        print("\nSDT+ FAILED — exact traceback (no blind retry):", flush=True)
        traceback.print_exc()
        print("Peak memory at failure:", peak_mem_gib(), flush=True)
        raise


if __name__ == "__main__":
    main()
