#!/usr/bin/env python3
"""SDT GPTQ forensic audit — read-only w.r.t. sdt_kaggle_experiment.py.

Run 2C red flag: 0% T2 (pure 1.73-bit single-ternary) reached KLD 0.03018,
~equal to unquantized FP32 weights (0.02513) and 5.4x better than 100%
INT4 (0.16252), while 100% T2 was flat (0.03035). This audit tests the
prime suspect — `gptq_block_diffuse` — on 2-3 real layers of
Qwen/Qwen3-1.7B in fp16, plus a calibration/eval overlap check:

  1. Strict discreteness: unique values per 128-element group after
     subtracting row_bias (MUST be <= 3 for T1, <= 9 for T2).
  2. rel_l2_err / max_abs_err vs original fp16 weights, GPTQ vs
     non-GPTQ (if GPTQ rel_l2_err ~ 0.00 instead of ~0.4-0.5, the
     weights were NOT actually ternary-quantized).
  3. Single-column identity demo: quant_fn on one [O,1] column —
     the exact call gptq_block_diffuse makes for 127 of 128 columns
     per block (line 960 of sdt_kaggle_experiment.py).
  4. Calibration vs eval overlap (exact text + token overlap).

Writes sdt_outputs/gptq_audit/sdt_gptq_audit.json + .md and prints
everything to stdout (flush=True). No full-model sweep, no retries.
"""
import gc
import json
import re
import time
from pathlib import Path

import torch

from sdt_kaggle_experiment import (
    SDTConfig,
    build_public_calibration_samples,
    build_public_eval_kld_slices,
    collect_calibration_stats,
    discover_target_linear_layers,
    get_module_by_name,
    gptq_block_diffuse,
    quantize_dual_ternary_groups,
    quantize_single_ternary_groups,
)

MODEL_ID = "Qwen/Qwen3-1.7B"
OUT_DIR = Path("sdt_outputs/gptq_audit")
T0 = time.time()


def wall():
    return round((time.time() - T0) / 60.0, 1)


def log(msg):
    print(f"[{wall():6.1f}m] {msg}", flush=True)


def group_unique_stats(w_hat, beta, group_size=128):
    """Unique-value count per 128-element group after subtracting row_bias.

    w_hat: [O, in] fp32. beta: [O] row bias. True ternary => <= 3 unique
    values per group; true dual-ternary => <= 9.
    """
    w = w_hat.to(torch.float32)
    centered = w - beta.to(torch.float32).unsqueeze(1)
    out_f, in_f = centered.shape
    pad = (group_size - in_f % group_size) % group_size
    if pad:
        centered = torch.nn.functional.pad(centered, (0, pad), value=0.0)
    g = centered.view(out_f, -1, group_size)
    # Exact unique count per group (fp32 arithmetic: alpha*t is exact).
    max_u, total_u, n_groups = 0, 0, 0
    frac_le3, frac_le9 = 0, 0
    for gi in range(g.shape[1]):
        grp = g[:, gi, :]
        # torch.unique per row is slow in a loop; use sorted + diff on GPU.
        srt, _ = torch.sort(grp, dim=1)
        diff = torch.cat(
            [torch.ones((out_f, 1), device=grp.device, dtype=torch.bool),
             (srt[:, 1:] != srt[:, :-1])],
            dim=1,
        )
        cnt = diff.sum(dim=1)
        max_u = max(max_u, int(cnt.max().item()))
        total_u += int(cnt.sum().item())
        n_groups += out_f
        frac_le3 += int((cnt <= 3).sum().item())
        frac_le9 += int((cnt <= 9).sum().item())
    return {
        "max_unique_per_group": max_u,
        "mean_unique_per_group": round(total_u / max(1, n_groups), 2),
        "frac_groups_le3": round(frac_le3 / max(1, n_groups), 4),
        "frac_groups_le9": round(frac_le9 / max(1, n_groups), 4),
    }


def err_stats(w_orig, w_hat):
    wf = w_orig.detach().to(torch.float32)
    wh = w_hat.detach().to(torch.float32)
    rel = float((wf - wh).norm().item() / max(wf.norm().item(), 1e-8))
    mx = float((wf - wh).abs().max().item())
    return {"rel_l2_err": round(rel, 6), "max_abs_err": round(mx, 6)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {"model": MODEL_ID, "dtype": "fp16", "layers": {}}
    cfg = SDTConfig(
        model_id=MODEL_ID,
        dtype="fp16",
        mode="joint",
        granularity="matrix",
        act_quant="int8_per_token",
        use_gptq_diffusion=True,
        run_int4_equal_bpw_baseline=False,
        run_generation_probes=False,
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ---- Overlap check (runtime, on the real built lists) ----
    log("=== Overlap check: calibration vs held-out KLD slices ===")
    calib = build_public_calibration_samples()
    eval_slices = build_public_eval_kld_slices()
    calib_texts = {re.sub(r"\s+", " ", s["text"]).strip().lower() for s in calib}
    eval_texts = {}
    for k, texts in eval_slices.items():
        for t in texts:
            eval_texts[re.sub(r"\s+", " ", t).strip().lower()] = k
    shared = sorted(set(calib_texts) & set(eval_texts))
    log(f"Calibration texts: {len(calib_texts)} | Eval texts: {len(eval_texts)} "
        f"| Exact-text overlap: {len(shared)}")

    def toks(s):
        return set(re.findall(r"[a-z0-9]+", s))

    max_tok_overlap = 0.0
    for e in eval_texts:
        for c in calib_texts:
            ov = len(toks(e) & toks(c)) / max(1, len(toks(e)))
            max_tok_overlap = max(max_tok_overlap, ov)
    log(f"Max per-text token overlap (shared vocab / eval tokens): {max_tok_overlap:.2f}")
    results["overlap"] = {
        "n_calib_texts": len(calib_texts),
        "n_eval_texts": len(eval_texts),
        "exact_text_overlap": len(shared),
        "shared_texts": shared,
        "max_token_overlap": round(max_tok_overlap, 4),
    }

    # ---- Load model (fp16, as in Run 2C) ----
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log(f"Loading {MODEL_ID} (fp16)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.eval()
    target_layers = discover_target_linear_layers(model)
    log(f"Target body layers: {len(target_layers)}")

    # Pick 3 layers by suffix: q_proj L0, down_proj L2, gate_proj L2.
    wanted = ["layers.0.self_attn.q_proj", "layers.2.mlp.down_proj", "layers.2.mlp.gate_proj"]
    picked = [n for n in target_layers if any(n.endswith(w) for w in wanted)]
    log(f"Audit layers: {picked}")

    # Real Hessian (full_h) for just these layers, via one calibration pass.
    subset = {n: target_layers[n] for n in picked}
    log("Collecting calibration stats (full Hessian for the 3 audit layers)...")
    stats = collect_calibration_stats(model, tokenizer, subset, calib, cfg)
    log(f"full_h collected for {len(stats.full_h)} layers.")

    for name in picked:
        mod = get_module_by_name(model, name)
        w = mod.weight.detach().to(device)  # fp16
        d = stats.diag_h[name].to(device)
        h = stats.full_h[name].to(device)
        log(f"--- {name} shape={list(w.shape)} ---")

        # Control: non-GPTQ T1 / T2 on the full matrix (proper 128-groups).
        t1, meta1 = quantize_single_ternary_groups(
            w, diag_hessian=d, group_size=cfg.group_size,
            use_hessian_grid=cfg.use_hessian_grid, n_grid=cfg.n_threshold_grid,
            use_row_bias=cfg.use_row_bias,
        )
        t2, meta2 = quantize_dual_ternary_groups(
            w, diag_hessian=d, group_size=cfg.group_size, mode=cfg.mode,
            use_hessian_grid=cfg.use_hessian_grid, n_grid=cfg.n_threshold_grid,
            use_row_bias=cfg.use_row_bias,
            ratio_min=cfg.alpha2_ratio_min, ratio_max=cfg.alpha2_ratio_max,
            joint_iters=cfg.joint_iters,
        )

        # GPTQ T1 / T2 / INT4 (fixed per-group grids — the patched
        # gptq_block_diffuse; precompute_quantized_banks uses the same calls).
        gptq_kw = dict(
            group_size=cfg.group_size, block_size=cfg.group_size,
            damp_ratio=cfg.gptq_damp_ratio,
            use_hessian_grid=cfg.use_hessian_grid, n_grid=cfg.n_threshold_grid,
            use_row_bias=cfg.use_row_bias, mode=cfg.mode,
            ratio_min=cfg.alpha2_ratio_min, ratio_max=cfg.alpha2_ratio_max,
            joint_iters=cfg.joint_iters,
        )
        t0 = time.time()
        g1 = gptq_block_diffuse(w, h, kind="t1", **gptq_kw)
        t_gptq_t1 = time.time() - t0
        t0 = time.time()
        g2 = gptq_block_diffuse(w, h, kind="t2", **gptq_kw)
        t_gptq_t2 = time.time() - t0
        t0 = time.time()
        g4 = gptq_block_diffuse(w, h, kind="int4", **gptq_kw)
        t_gptq_i4 = time.time() - t0
        log(f"GPTQ wall time: T1={t_gptq_t1:.1f}s T2={t_gptq_t2:.1f}s INT4={t_gptq_i4:.1f}s "
            f"for {w.shape[1]} columns")

        # Single-column identity demo: the exact call line 960 makes for i>=1.
        col = w[:, 0:1]
        d_col = d[0:1]
        q_col, _ = quantize_single_ternary_groups(
            col, diag_hessian=d_col, group_size=cfg.group_size,
            use_hessian_grid=cfg.use_hessian_grid, n_grid=cfg.n_threshold_grid,
            use_row_bias=cfg.use_row_bias,
        )
        col_diff = float((col.to(torch.float32) - q_col.to(torch.float32)).abs().max().item())
        log(f"Single-column demo: max|w_col - quantize(w_col)| = {col_diff:.8f} "
            f"(0.0 => quant_fn is the identity on one column)")

        # Row bias used for the discreteness check: the full-row weighted
        # mean (same formula the quantizers use; == meta1/meta2["beta"]).
        beta_row = (w.to(torch.float32) * d.to(torch.float32).unsqueeze(0)).sum(dim=1) / d.to(torch.float32).sum().clamp_min(1e-8)
        row = {}
        for label, wh in (
            ("t1_plain", t1),
            ("t2_plain", t2),
            ("t1_gptq", g1),
            ("t2_gptq", g2),
            ("int4_gptq", g4),
        ):
            u = group_unique_stats(wh, beta_row, group_size=cfg.group_size)
            e = err_stats(w, wh)
            row[label] = {**u, **e}
            log(f"  {label:9s} rel_l2={e['rel_l2_err']:.4f} max_abs={e['max_abs_err']:.4f} "
                f"max_uniq/group={u['max_unique_per_group']} mean_uniq={u['mean_unique_per_group']} "
                f"frac<=3={u['frac_groups_le3']} frac<=9={u['frac_groups_le9']}")
        row["single_column_identity_max_abs_diff"] = round(col_diff, 8)
        row["gptq_wall_s"] = {"t1": round(t_gptq_t1, 1), "t2": round(t_gptq_t2, 1), "int4": round(t_gptq_i4, 1)}
        row["shape"] = list(w.shape)
        results["layers"][name] = row
        del w, d, h, t1, t2, g1, g2, g4
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results["wall_clock_min"] = wall()
    (OUT_DIR / "sdt_gptq_audit.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# SDT GPTQ Audit", "",
             f"- Model: `{MODEL_ID}` fp16 | Wall: {wall():.1f} min",
             f"- Overlap: exact-text {results['overlap']['exact_text_overlap']}, "
             f"max token overlap {results['overlap']['max_token_overlap']}", ""]
    for name, row in results["layers"].items():
        lines.append(f"## `{name}`")
        for label in ("t1_plain", "t2_plain", "t1_gptq", "t2_gptq", "int4_gptq"):
            r = row[label]
            lines.append(f"- {label}: rel_l2={r['rel_l2_err']} max_abs={r['max_abs_err']} "
                         f"max_uniq={r['max_unique_per_group']} mean_uniq={r['mean_unique_per_group']} "
                         f"frac<=3={r['frac_groups_le3']} frac<=9={r['frac_groups_le9']}")
        lines.append(f"- single-column identity max|diff| = {row['single_column_identity_max_abs_diff']}")
        lines.append("")
    (OUT_DIR / "sdt_gptq_audit_report.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"Done. Wall {wall():.1f} min. Saved {OUT_DIR}/sdt_gptq_audit.json + sdt_gptq_audit_report.md")


if __name__ == "__main__":
    main()
